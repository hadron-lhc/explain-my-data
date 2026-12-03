import { DurableObject } from "cloudflare:workers";

const PORT = 8000;
const INACTIVITY_TIMEOUT_MS = 60 * 1000;
const MAX_SESSION_MS = 5 * 60 * 1000;
const HEALTH_TIMEOUT_MS = 30_000;
const HEALTH_POLL_INTERVAL_MS = 300;

// Tope propio: Cloudflare no ofrece spending limit para Containers.
// 25 GiB-hora/mes incluidos con 1 GiB = 25 horas de contenedor
// despierto. Cortamos a las 20 horas para dejar margen de error.
const MONTHLY_BUDGET_MS = 20 * 60 * 60 * 1000;
const COLD_START_MS = 10 * 1000;
const DAILY_REQUEST_LIMIT = 100;

const API_ROUTES = new Set(["/analyze", "/clean", "/report"]);

// Los endpoints de API solo se aceptan desde la SPA del mismo origen.
// Los escáneres de bots (GET/POST a rutas aleatorias, .env, etc.) no
// llegan a despertar el contenedor y no consumen franquicia.
const MAX_API_BODY_BYTES = 25 * 1024 * 1024;

function isBrowserApiRequest(request, url) {
  const contentType = request.headers.get("content-type") ?? "";

  if (!contentType.toLowerCase().startsWith("multipart/form-data")) {
    return false;
  }

  // Los navegadores envían Origin en POST (incluso same-origin) y
  // Sec-Fetch-Site. Exigir Origin bloquea scripts y bots directos.
  if (request.headers.get("origin") !== url.origin) {
    return false;
  }

  const fetchSite = request.headers.get("sec-fetch-site");

  if (fetchSite && fetchSite !== "same-origin") {
    return false;
  }

  const contentLength = Number(request.headers.get("content-length") ?? 0);

  if (contentLength > MAX_API_BODY_BYTES) {
    return false;
  }

  return true;
}

function jsonResponse(body, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      "content-type": "application/json; charset=utf-8",
    },
  });
}

function monthKey(timestamp) {
  const date = new Date(timestamp);
  const month = String(date.getUTCMonth() + 1).padStart(2, "0");
  return `${date.getUTCFullYear()}-${month}`;
}

function dayKey(timestamp) {
  const date = new Date(timestamp);
  const day = String(date.getUTCDate()).padStart(2, "0");
  return `${monthKey(timestamp)}-${day}`;
}

export class ExplainMyData extends DurableObject {
  constructor(ctx, env) {
    super(ctx, env);

    if (ctx.container?.running) {
      void ctx.blockConcurrencyWhile(() =>
        ctx.container.setInactivityTimeout(INACTIVITY_TIMEOUT_MS)
      );
    }
  }

  async loadUsage(now) {
    const stored = await this.ctx.storage.get("usage");
    const usage = stored ?? {
      month: monthKey(now),
      day: dayKey(now),
      activeMs: 0,
      lastRequestAt: 0,
      dayRequests: 0,
    };

    if (usage.month !== monthKey(now)) {
      usage.month = monthKey(now);
      usage.activeMs = 0;
      usage.lastRequestAt = 0;
    }

    if (usage.day !== dayKey(now)) {
      usage.day = dayKey(now);
      usage.dayRequests = 0;
    }

    return usage;
  }

  async checkBudget() {
    const now = Date.now();
    const usage = await this.loadUsage(now);
    const running = Boolean(this.ctx.container?.running);

    if (running && usage.lastRequestAt > 0) {
      usage.activeMs += Math.min(
        now - usage.lastRequestAt,
        INACTIVITY_TIMEOUT_MS
      );
    } else if (!running) {
      usage.activeMs += COLD_START_MS;
    }

    if (usage.activeMs >= MONTHLY_BUDGET_MS) {
      await this.ctx.storage.put("usage", usage);
      return { allowed: false, reason: "monthly" };
    }

    if (usage.dayRequests >= DAILY_REQUEST_LIMIT) {
      await this.ctx.storage.put("usage", usage);
      return { allowed: false, reason: "daily" };
    }

    usage.dayRequests += 1;
    usage.lastRequestAt = now;
    await this.ctx.storage.put("usage", usage);

    return { allowed: true };
  }

  async recordIdle() {
    const now = Date.now();
    const usage = await this.ctx.storage.get("usage");

    if (!usage || usage.month !== monthKey(now) || usage.lastRequestAt <= 0) {
      return;
    }

    usage.activeMs += Math.min(
      now - usage.lastRequestAt,
      INACTIVITY_TIMEOUT_MS
    );
    usage.lastRequestAt = 0;
    await this.ctx.storage.put("usage", usage);
  }

  async usage() {
    const now = Date.now();
    const usage = await this.loadUsage(now);
    let activeMs = usage.activeMs;

    if (this.ctx.container?.running && usage.lastRequestAt > 0) {
      activeMs += Math.min(
        now - usage.lastRequestAt,
        INACTIVITY_TIMEOUT_MS
      );
    }

    return {
      month: monthKey(now),
      activeMs,
      budgetMs: MONTHLY_BUDGET_MS,
      remainingMs: Math.max(0, MONTHLY_BUDGET_MS - activeMs),
      day: dayKey(now),
      dayRequests: usage.dayRequests,
      dailyRequestLimit: DAILY_REQUEST_LIMIT,
      containerRunning: Boolean(this.ctx.container?.running),
    };
  }

  async ensureContainer() {
    const container = this.ctx.container;

    if (!container) {
      throw new Error("No container is configured for this Durable Object.");
    }

    if (!container.running) {
      container.start({
        image: container.images.base,
        // basic: 1/4 vCPU, 1 GiB de RAM, 4 GB de disco. Alcanza para
        // el análisis (pico medido ~155 MB) y multiplica por 3 la
        // franquicia frente a 3 GiB.
        instance: "basic",
        enableInternet: false,
        env: {
          EMD_MAX_UPLOAD_BYTES: "20971520",
        },
      });

      await container.setInactivityTimeout(INACTIVITY_TIMEOUT_MS);
      await this.ctx.storage.setAlarm(Date.now() + MAX_SESSION_MS);

      this.ctx.waitUntil(
        container
          .monitor()
          .catch((error) => {
            console.error("Container stopped:", error);
          })
          .finally(() => this.recordIdle())
      );
    }

    return container;
  }

  async alarm() {
    if (this.ctx.container?.running) {
      await this.ctx.container.destroy(
        "Maximum container session duration exceeded."
      );
    }

    await this.recordIdle();
  }

  async waitForHealth(container) {
    const port = container.getTcpPort(PORT);
    const deadline = Date.now() + HEALTH_TIMEOUT_MS;
    let lastError;

    while (Date.now() < deadline) {
      try {
        const response = await port.fetch("http://container/health");

        if (response.ok) {
          return;
        }
      } catch (error) {
        lastError = error;
      }

      await new Promise((resolve) =>
        setTimeout(resolve, HEALTH_POLL_INTERVAL_MS)
      );
    }

    throw new Error(
      `Container did not become healthy: ${lastError?.message ?? "timeout"}`
    );
  }

  async fetch(request) {
    const budget = await this.checkBudget();

    if (!budget.allowed) {
      if (this.ctx.container?.running) {
        await this.ctx.container.destroy(
          budget.reason === "monthly"
            ? "Monthly compute budget reached."
            : "Daily request limit reached."
        );
      }

      const detail =
        budget.reason === "monthly"
          ? "Monthly compute budget reached. The service will be available again next month."
          : "Daily request limit reached. Please try again tomorrow.";

      return jsonResponse({ detail }, 429);
    }

    try {
      const container = await this.ensureContainer();
      await this.waitForHealth(container);

      const containerUrl = request.url.replace(/^https:/, "http:");
      return container.getTcpPort(PORT).fetch(containerUrl, request);
    } catch (error) {
      console.error("Container request failed:", error);
      return new Response(
        `Container unavailable: ${
          error instanceof Error ? error.message : String(error)
        }`,
        { status: 503 }
      );
    }
  }
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);

    if (url.pathname === "/health") {
      return jsonResponse({ status: "ok" });
    }

    // Diagnóstico del tope mensual sin despertar el contenedor.
    if (url.pathname === "/usage" && request.method === "GET") {
      const container = env.EXPLAIN_MY_DATA.getByName("main");
      return jsonResponse(await container.usage());
    }

    if (!API_ROUTES.has(url.pathname) || request.method !== "POST") {
      return new Response("Not found", { status: 404 });
    }

    if (!isBrowserApiRequest(request, url)) {
      return jsonResponse({ detail: "Forbidden." }, 403);
    }

    const container = env.EXPLAIN_MY_DATA.getByName("main");
    return container.fetch(request);
  },
};
