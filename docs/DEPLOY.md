# Deploy en Cloudflare

Arquitectura: el **Worker** sirve la SPA como **Workers Static
Assets** en el edge y solo enruta `POST /analyze`, `POST /clean` y
`POST /report` a un **Container** administrado por un Durable Object
con el scheduling policy `durable_object` (FastAPI en :8000). El
contenedor hace scale-to-zero a los 60 segundos de inactividad y tiene
un tope duro de 10 minutos por sesión; solo se cobra el tiempo con
instancias activas.

```
usuario → Worker (app.explainmydata.help)
            ├─ /, /app.js, /style.css, ... → Static Assets (edge, sin container)
            ├─ /health                     → 200 estático (sin container)
            ├─ /usage    (GET)             → tope mensual (sin container)
            ├─ /analyze  (POST)            → Container
            ├─ /clean    (POST)            → Container
            ├─ /report   (POST)            → Container
            └─ resto                       → 404 (sin container)

Container (python:3.12-slim, uvicorn :8000)
  ├─ /health  → ok
  ├─ /analyze → análisis
  ├─ /clean   → limpieza (json | ?format=csv)
  └─ /report  → informe HTML autocontenido
```

## Prerrequisitos

- Cuenta Cloudflare con **Workers Paid** (los Containers requieren el
  plan de pago).
- Docker corriendo localmente (`docker info` debe salir bien) con el
  plugin **buildx** (`docker buildx version`). En Ubuntu se instala con
  `sudo apt install docker-buildx`.
- Node 22+ y `npm`.
- `uv` (para el workflow de CI; el build del contenedor usa la imagen
  oficial de uv, no requiere uv local).

## Deploy manual

```bash
npm install                 # dependencias del Worker (wrangler)
npx wrangler login          # o exportar CLOUDFLARE_API_TOKEN
npx wrangler deploy
```

Wrangler construye la imagen con Docker (`linux/amd64`), la sube al
registro de Cloudflare y despliega el Worker. El primer build es el
más lento; los siguientes reutilizan capas en caché.

Tras el primer deploy, esperá unos minutos antes de probar: Cloudflare
puede tardar en aprovisionar los containers. URL final:

```
https://app.explainmydata.help
```

El Worker también queda expuesto en
`https://explain-my-data.<tu-subdominio>.workers.dev` como fallback.
La URL principal usa el custom domain de `wrangler.jsonc` (`routes`
con `custom_domain: true`). Si el subdominio `workers.dev` de la
cuenta está degradado (NXDOMAIN), el custom domain sigue funcionando.
Ese hostname `workers.dev` es público y los escáneres de bots lo
prueban: si no se necesita como fallback, poner `"workers_dev": false`
en `wrangler.jsonc` para reducir superficie.

## CI/CD (GitHub Actions)

`.github/workflows/deploy.yml` despliega en cada push a `main` (y
manualmente vía *workflow_dispatch*). Requiere dos secrets en el
repositorio de GitHub:

| Secret | Cómo obtenerlo |
|--------|----------------|
| `CLOUDFLARE_API_TOKEN` | Dashboard → My Profile → API Tokens → Create Token (permisos: Account / Containers Edit, Workers Scripts Edit, Workers Bundles Edit) |
| `CLOUDFLARE_ACCOUNT_ID` | Dashboard → Workers & Pages → URL de la cuenta (o `npx wrangler whoami`) |

El workflow de CI (`.github/workflows/ci.yml`) corre `ruff` y `pytest`
en cada push/PR sin necesitar secrets.

## Configuración

| Variable | Default | Descripción |
|----------|---------|-------------|
| `EMD_MAX_UPLOAD_BYTES` | 20971520 (20MB) | Límite de upload; se configura en `worker/index.js` (`env` de `container.start()`) o en el Dockerfile |

CSVs de trabajo esperados: <5MB. El límite de 20MB es un techo con
holgura, no un objetivo.

Los timeouts, el tamaño de instancia y el tope de gasto se ajustan en
`worker/index.js`: `INACTIVITY_TIMEOUT_MS` (60s), `MAX_SESSION_MS`
(5 min), `MONTHLY_BUDGET_MS` (20 h) e `instance` (`basic`).

## Costos y ciclo de vida

- **Workers Paid**: $5/mes (incluye Containers).
- Instancia **`basic`** (1/4 vCPU, 1 GiB de RAM, 4 GB de disco). Se
  elige en `worker/index.js` (`instance` de `container.start()`). El
  policy `durable_object` acepta `lite`, `basic`, `standard-1` a
  `standard-4` o un objeto custom. `basic` es suficiente: el pico de
  RAM medido con un CSV de 4 MB es ~155 MB. La versión anterior usaba
  3-4 GiB y por eso consumía la franquicia en pocos días.
- **La SPA y `/health` no despiertan el contenedor**: se sirven en el
  edge (Static Assets) o en el Worker. Solo los `POST` a `/analyze`,
  `/clean` y `/report` enrutan al Durable Object.
- Scale-to-zero a los **60 segundos** de inactividad
  (`INACTIVITY_TIMEOUT_MS` en `worker/index.js`). Además, un alarm del
  Durable Object destruye el contenedor a los **5 minutos** de sesión
  (`MAX_SESSION_MS`) como tope duro.
- El Worker siempre enruta al Durable Object `main`, así que hay una
  sola instancia. El policy `durable_object` no usa `max_instances`.
- **Franquicia**: 25 GiB-hora/mes. Con 1 GiB equivale a **25 horas**
  de contenedor despierto por mes (el CPU incluido, 375 vCPU-min, da
  las mismas ~25 h a 1/4 de vCPU). Una sesión típica de análisis
  cuesta ~1 minuto, así que entran ~1.200-1.500 sesiones/mes. La caché
  de análisis evita recalcular el mismo CSV en `/report` y `/clean`.
- **Tope propio**: Cloudflare no ofrece spending limit para
  Containers. El Durable Object acumula el tiempo activo estimado en
  `usage:YYYY-MM` y, al llegar a **20 h/mes** (80% de la franquicia),
  responde `429` y destruye el contenedor. También limita a 100
  requests/día. El estado se consulta con `GET /usage` sin despertar
  el contenedor.
- Conviene configurar alertas de presupuesto en el dashboard
  (Billing → Billable Usage) en $1/$5/$10 como segunda red de
  seguridad.

## Control de bots

El Worker filtra antes de despertar el contenedor:

- Solo `POST /analyze`, `/clean` y `/report` llegan al Durable
  Object; cualquier otro path o método responde `404` en el edge.
- Esos POST deben venir de la SPA del mismo origen (`Origin` igual
  al del sitio, `Content-Type: multipart/form-data`) y no superar
  25 MB de `Content-Length`. Si no, responden `403` y el contenedor
  no arranca.
- Siguen activos el tope mensual (20 h) y el límite diario de 100
  POST que corta el Durable Object.

Para reducir el ruido de escáneres conviene, además:

- Activar **Bot Fight Mode** en el dominio.
- Crear una regla de **WAF Rate Limiting** para
  `POST /analyze|/clean|/report` (por ejemplo, 20 req/min por IP).
  Es la capa más efectiva contra bots que imitan un navegador.
- Revisar `GET /usage`: si `dayRequests` sube sin uso real, hay
  tráfico automatizado.

Los escáneres de rutas típicas (`/.env`, `/phpinfo.php`,
`/wp-admin/...`, `/aws-exports.js`) ya responden `404` en el edge y
no consumen franquicia.

## Operación

```bash
curl https://app.explainmydata.help/usage  # tope mensual
npx wrangler containers list              # aplicaciones de containers
npx wrangler containers instances <ID>    # instancias de una aplicación
npx wrangler containers images list       # imágenes en el registro
npx wrangler tail                         # logs del Worker
```

Logs y métricas del container: Dashboard → Workers & Pages →
Containers.

## Troubleshooting

- **`unknown flag: --load` al construir**: falta el plugin buildx.
  Instalar con `sudo apt install docker-buildx` y verificar con
  `docker buildx version`.
- **`This account cannot create applications with the "default"
  scheduling policy`**: usar `scheduling_policy: "durable_object"` en
  `wrangler.jsonc` (ya configurado).
- **`unknown instance type` al iniciar**: el policy `durable_object`
  acepta `lite`, `basic`, `standard-1`, `standard-2`, `standard-3`,
  `standard-4` o un objeto custom; no acepta `dev` ni `standard`. La
  instancia usada es `basic` (1/4 vCPU, 1 GiB).
- **La SPA no carga o da 404**: verificar que `assets.directory` en
  `wrangler.jsonc` apunte a `./web/frontend` y que el deploy haya
  subido los assets. Los archivos estáticos no pasan por el
  contenedor.
- **`/analyze` da 404**: el Worker solo acepta `POST` en `/analyze`,
  `/clean` y `/report`. Un `GET` o una ruta distinta no despierta el
  contenedor.
- **El Worker responde pero `/analyze` da error o 503**: el container
  aún se está aprovisionando (solo los primeros minutos tras el
  deploy) o está arrancando en frío. Esperar y reintentar.
- **El container reinicia por falta de memoria**: subir `memoryMib`
  (por ejemplo a 4096) en el objeto `instance` de `worker/index.js`.
- **Apple Silicon / ARM**: el build es `linux/amd64`; Docker Desktop
  lo maneja vía emulation. Si el build falla, verificar que la
  plataforma emulada esté habilitada en Docker Desktop.
- **Deploy desde CI falla en el build**: verificar que el token tenga
  permisos de Containers y que `CLOUDFLARE_ACCOUNT_ID` esté seteado.
- **Costo alto de Containers**: confirmar que la SPA se sirve como
  Static Assets (sin container), que `INACTIVITY_TIMEOUT_MS` es 60s y
  que la instancia es `basic` (1 GiB). Un `standard-1` (4 GiB) con
  timeout de 10 min multiplica el consumo. Revisar `GET /usage` para
  ver el tiempo activo estimado del mes.
- **`429` con "Monthly compute budget reached"**: se alcanzó el tope
  propio de 20 h/mes. Es intencional; el servicio se reactiva al
  cambiar el mes o subiendo `MONTHLY_BUDGET_MS` en `worker/index.js`.
- **Upload rechazado con 413**: supera `EMD_MAX_UPLOAD_BYTES`
  (default 20MB).
