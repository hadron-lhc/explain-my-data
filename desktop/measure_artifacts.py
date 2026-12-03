"""Print per-file compressed package sizes for CI build artifacts."""

from __future__ import annotations

from pathlib import Path

BUNDLE_DIR = Path(__file__).resolve().parent / "src-tauri" / "target" / "release" / "bundle"


def main() -> None:
    if not BUNDLE_DIR.exists():
        raise SystemExit(f"Bundle directory not found: {BUNDLE_DIR}")

    for artifact in sorted(path for path in BUNDLE_DIR.rglob("*") if path.is_file()):
        size_mib = artifact.stat().st_size / (1024 * 1024)
        print(f"{size_mib:8.1f} MiB  {artifact.relative_to(BUNDLE_DIR)}")


if __name__ == "__main__":
    main()
