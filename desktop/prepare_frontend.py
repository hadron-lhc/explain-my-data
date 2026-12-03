"""Stage the web UI and its Plotly runtime for an offline desktop build."""

from __future__ import annotations

import shutil
from pathlib import Path

DESKTOP_DIR = Path(__file__).resolve().parent
REPO_DIR = DESKTOP_DIR.parent
FRONTEND_SOURCE = REPO_DIR / "web" / "frontend"
FRONTEND_TARGET = DESKTOP_DIR / "frontend-dist"


def main() -> None:
    shutil.rmtree(FRONTEND_TARGET, ignore_errors=True)
    shutil.copytree(FRONTEND_SOURCE, FRONTEND_TARGET)
    index = FRONTEND_TARGET / "index.html"
    content = index.read_text(encoding="utf-8")
    index.write_text(content, encoding="utf-8")


if __name__ == "__main__":
    main()
