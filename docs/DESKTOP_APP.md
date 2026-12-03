# Desktop application

The desktop app runs the existing analysis API on loopback and opens the existing
frontend in a Tauri window. CSV data and analysis stay on the user's computer. The
Python backend is packaged as a PyInstaller one-file executable; the app uses the
operating system webview instead of shipping a full browser runtime.

## Build locally

Requirements: Python 3.12, `uv`, Node.js 22, Rust 1.92.0, and the Tauri system
dependencies for the current operating system. Linux builds require WebKitGTK 4.1
and the native libraries listed in `.github/workflows/desktop.yml`.

From the repository root:

```bash
uv sync --frozen --no-dev
uv run --with-requirements desktop/requirements-build.txt -- pyinstaller \
  --clean --noconfirm --onefile --strip --name emd-backend \
  --distpath desktop/backend-onefile-dist --workpath desktop/build/pyinstaller \
  --specpath desktop/build --additional-hooks-dir desktop/hooks --paths . \
  --exclude-module pandas.tests --exclude-module scipy.tests \
  --exclude-module numpy.tests --exclude-module plotly.tests \
  --exclude-module pytest \
  --exclude-module pygments --exclude-module py --exclude-module pluggy \
  --exclude-module iniconfig --exclude-module setuptools --exclude-module wheel \
  --exclude-module uvloop --exclude-module httptools --exclude-module websockets \
  --exclude-module watchfiles --exclude-module yaml \
  --hidden-import web.backend.main desktop/server.py
cd desktop
npm ci
npm run build
```

The installer is written under `desktop/src-tauri/target/release/bundle/`. The
desktop build workflow creates a Linux `.deb`, Windows `.exe`, and macOS `.dmg` when
manually started or when a `v*` tag is pushed. It records the size of each installer
and uploads the installers as workflow artifacts. On version tags, it also attaches
them to a GitHub Release. Release signing and macOS notarization are not configured
yet, so operating systems may show an unsigned-app warning.

## Size and runtime choices

- Tauri uses each OS's webview. Windows uses WebView2 and the small bootstrapper to
  install it when absent; this requires internet during installation on affected
  systems. An offline runtime bundle would add around 127 MiB to the installer.
- PyInstaller uses one-file mode to keep the installed app small. It extracts its
  backend into a temporary directory at startup; this trade-off is measured below.
- Build-only PyInstaller and Rust/Node tools are not part of the app runtime.
- The Plotly JavaScript bundle is served from the packaged Python dependency, which
  avoids copying a second copy into the Tauri frontend. HTML reports embed the same
  Plotly bundle so they can be viewed offline. The one-folder build contains 4.2 MiB
  of Plotly data, while the staged Tauri frontend is 116 KiB and contains no copy.
- SciPy remains included because the analysis uses its statistical tests. Its
  installed footprint is measured before PyInstaller pruning below; removing it
  would require validated replacements for those calculations.
- The backend binds to loopback on a free port selected at startup, and the Tauri
  window receives that port before frontend scripts load.

## Baseline before packaging

On the development Linux environment, the installed package directories occupy
approximately:

| Package | Installed size |
| --- | ---: |
| NumPy | 34 MiB |
| pandas | 50 MiB |
| SciPy | 92 MiB |
| Plotly | 40 MiB |
| FastAPI + Uvicorn | 2.4 MiB |

This is an upper-bound reference from the full development environment, not the
installed application size. It includes files such as pandas tests, Plotly's
Jupyter extension, and modules PyInstaller may omit. Native installer sizes still
need to be established per platform.

The measured Linux PyInstaller one-folder backend is **171 MiB** after excluding
development modules and stripping native binaries. The one-file backend is **71 MiB**
and took **1.14 seconds** to start to `--help` on the development machine; it extracts
the larger bundle into a temporary directory at launch. Since the backend alone is
larger than the original 50 MiB installer goal, the working goal is now at most 90 MiB
downloaded and 100 MiB installed, pending measurements of complete native installers.
A complete Linux installer has not been built on this machine because WebKitGTK is
missing and root access is unavailable; the GitHub build runner installs that
prerequisite. The packaged backend's `/health` endpoint returned
`{"status":"ok"}`.

## Limitations to resolve before public release

- The initial workflow builds the architecture native to each GitHub runner; macOS
  Intel and Apple Silicon may need separate runner builds.
- The initial Linux artifact is a Debian package for Ubuntu 24.04 x64. Other Linux
  distributions need a compatible package or a separately built AppImage.
- Windows installation may rely on the WebView2 runtime being present. An offline
  installer that bundles that runtime would increase its size substantially.
- The original 50 MiB download goal is not met by the backend alone. The working
  targets of 90 MiB downloaded and 100 MiB installed remain provisional until native
  artifacts are built and measured.
- The application binds only to `127.0.0.1`; it is not intended to expose the API
  to a network.
