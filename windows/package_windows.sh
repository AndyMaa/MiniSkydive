#!/bin/bash
# Build a zero-secret, self-bootstrapping Windows 10/11 App distribution (`dist/MiniSkydive-Windows-x64.zip`).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
OUT_DIR="$ROOT/dist"
ZIP_NAME="${SKYDIVE_WIN_ZIP_NAME:-MiniSkydive-Windows-x64.zip}"
ZIP_PATH="$OUT_DIR/$ZIP_NAME"
EXE_NAME="${SKYDIVE_WIN_EXE_NAME:-MiniSkydive-Windows-x64-Setup.exe}"
EXE_PATH="$OUT_DIR/$EXE_NAME"

mkdir -p "$OUT_DIR"
STAGE="$(mktemp -d "${TMPDIR:-/tmp}/miniskydive-win.XXXXXXXX")"
trap 'rm -rf "$STAGE"' EXIT

PKG="$STAGE/MiniSkydive-Windows"
mkdir -p "$PKG/assets" "$PKG/models" "$PKG/runtime" "$PKG/windows"

# Copy clean source & config (strictly excluding .env.local, runs, caches)
cp "$ROOT/pyproject.toml" "$PKG/pyproject.toml"
cp "$ROOT/config.toml" "$PKG/config.toml"
rsync -a --exclude '__pycache__' --exclude '*.pyc' --exclude '*.pyo' --exclude '*.egg-info' --exclude '.DS_Store' \
  "$ROOT/src" "$PKG/"
rsync -a --exclude '.DS_Store' "$ROOT/plugin" "$PKG/"
cp "$ROOT/windows/miniskydive_win.py" "$PKG/windows/miniskydive_win.py"
cp "$ROOT/windows/install_windows.bat" "$PKG/windows/install_windows.bat"
cp "$ROOT/windows/start_windows.bat" "$PKG/windows/start_windows.bat"
cp "$ROOT/windows/build_exe.bat" "$PKG/build_exe.bat"

# Bundle Silero VAD ONNX (~1.8 MB) + SenseVoice-Small int8 (~228 MB, zero runtime download/hang!) + multi-size .ico
CACHE_DIR="${SKYDIVE_BUILD_CACHE:-$HOME/.cache/miniskydive-build}"
mkdir -p "$CACHE_DIR" "$PKG/models/sensevoice"

SENSEVOICE_CACHE="$HOME/Library/Application Support/Skydive-Agent/models/sensevoice"
BUILD_SV_CACHE="$CACHE_DIR/sensevoice"
if [ "${SKYDIVE_BUNDLE_SENSEVOICE:-1}" = "1" ]; then
  mkdir -p "$BUILD_SV_CACHE"
  for fname in tokens.txt model.int8.onnx; do
    if [ -s "$SENSEVOICE_CACHE/$fname" ]; then
      cp "$SENSEVOICE_CACHE/$fname" "$PKG/models/sensevoice/$fname"
    elif [ -s "$BUILD_SV_CACHE/$fname" ]; then
      cp "$BUILD_SV_CACHE/$fname" "$PKG/models/sensevoice/$fname"
    else
      echo "==> Fetching SenseVoice-Small ($fname) into build cache..."
      curl -fL --retry 3 -o "$BUILD_SV_CACHE/$fname.part" \
        "https://hf-mirror.com/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main/$fname"
      mv "$BUILD_SV_CACHE/$fname.part" "$BUILD_SV_CACHE/$fname"
      cp "$BUILD_SV_CACHE/$fname" "$PKG/models/sensevoice/$fname"
    fi
  done
fi

# Pre-bundle standalone Windows x64 `uv.exe` so Windows setup never hangs trying to reach github.com!
CACHED_UV_ZIP="$CACHE_DIR/uv-x86_64-pc-windows-msvc.zip"
if [ ! -s "$CACHED_UV_ZIP" ]; then
  echo "==> Caching standalone Windows uv.exe into $CACHED_UV_ZIP ..."
  /usr/bin/curl -fL --retry 3 -x "${https_proxy:-http://127.0.0.1:7890}" \
    -o "$CACHED_UV_ZIP.part" "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip" \
    || /usr/bin/curl -fL --retry 3 -o "$CACHED_UV_ZIP.part" \
    "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip"
  mv "$CACHED_UV_ZIP.part" "$CACHED_UV_ZIP"
fi
unzip -qo "$CACHED_UV_ZIP" -d "$PKG/runtime"

if [ -x "$ROOT/.venv/bin/python" ]; then
  SILERO_ONNX="$("$ROOT/.venv/bin/python" -c 'from skydive_agent.audio.vad import _locate_silero_onnx; print(_locate_silero_onnx())' 2>/dev/null || true)"
  if [ -n "$SILERO_ONNX" ] && [ -f "$SILERO_ONNX" ]; then
    cp "$SILERO_ONNX" "$PKG/models/silero_vad.onnx"
  fi
  "$ROOT/.venv/bin/python" - "$ROOT" "$PKG/assets/MiniSkydive.ico" <<'PY'
import sys
from pathlib import Path
from PIL import Image, ImageDraw

root, out_ico = Path(sys.argv[1]), Path(sys.argv[2])
icns = root / "app" / "Resources" / "AppIcon.icns"
im = None
if icns.is_file():
    try:
        im = Image.open(icns).convert("RGBA")
    except Exception:
        im = None
if im is None:
    im = Image.new("RGBA", (256, 256), (17, 24, 39, 255))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([16, 16, 240, 240], radius=56, fill=(15, 23, 42, 255), outline=(56, 189, 248, 255), width=8)
    d.ellipse([68, 68, 188, 188], fill=(56, 189, 248, 255))
im.save(out_ico, format="ICO", sizes=[(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)])
PY
fi

# Self-bootstrapping PowerShell runtime provisioner (auto-fetches standalone Python 3.12 via uv if Python isn't installed!)
cat > "$PKG/runtime/bootstrap.ps1" <<'PS1'
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$RunsDir = Join-Path $Root "runs"
New-Item -ItemType Directory -Force -Path $RunsDir | Out-Null
$VenvPy = Join-Path $Root ".venv\Scripts\python.exe"
$ReadyStamp = Join-Path $Root ".venv\.miniskydive_win_ready_v2"
$AppSupport = Join-Path $env:LOCALAPPDATA "MiniSkydive\models"
New-Item -ItemType Directory -Force -Path $AppSupport | Out-Null
$BundledVad = Join-Path $Root "models\silero_vad.onnx"
$DestVad = Join-Path $AppSupport "silero_vad.onnx"
if ((Test-Path $BundledVad) -and !(Test-Path $DestVad)) {
    Copy-Item $BundledVad $DestVad -Force
}

$SrcDir = Join-Path $Root "src"
if ((Test-Path $ReadyStamp) -and (Test-Path $VenvPy)) {
    $env:PYTHONPATH = $SrcDir
    & $VenvPy -c "import skydive_agent, uvicorn, starlette, httpx, PIL" 2>$null
    if ($LASTEXITCODE -eq 0) {
        exit 0
    }
    Remove-Item -Force $ReadyStamp -ErrorAction SilentlyContinue
}

Write-Host "==> MiniSkydive first-launch setup (Windows 10/11)..." -ForegroundColor Cyan
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

# Fast path: if a real Python 3.11+ (excluding Microsoft Store WindowsApps stub) is installed AND bundled uv.exe is absent
$FoundUv = Get-ChildItem -Path (Join-Path $Root "runtime") -Recurse -Filter "uv.exe" -ErrorAction SilentlyContinue | Select-Object -First 1
$SysPy = $null
foreach ($cand in @("py -3.12", "py -3.11", "python")) {
    try {
        $probe = Invoke-Expression "$cand -c `"import sys, venv; exe = sys.executable or ''; ok = (sys.version_info >= (3,11)) and ('WindowsApps' not in exe); print(exe if ok else '')`"" 2>$null
        if ($probe -and ($LASTEXITCODE -eq 0)) { $SysPy = $cand; break }
    } catch {}
}

if ($SysPy -and !$FoundUv -and !(Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "[..] Using system Python ($SysPy) to create isolated environment..."
    Invoke-Expression "$SysPy -m venv `"$Root\.venv`""
    if (($LASTEXITCODE -ne 0) -or !(Test-Path $VenvPy)) {
        throw "System Python venv creation failed (exit $LASTEXITCODE)"
    }
    & $VenvPy -m pip install --timeout 20 --index-url "https://pypi.tuna.tsinghua.edu.cn/simple" --upgrade pip
    & $VenvPy -m pip install --timeout 30 --index-url "https://pypi.tuna.tsinghua.edu.cn/simple" -e $Root mss
    if ($LASTEXITCODE -ne 0) {
        & $VenvPy -m pip install --timeout 35 -e $Root mss
        if ($LASTEXITCODE -ne 0) {
            throw "pip install of MiniSkydive dependencies failed (exit $LASTEXITCODE)"
        }
    }
} else {
    $env:UV_HTTP_TIMEOUT = "35"
    $env:UV_DEFAULT_INDEX = "https://pypi.tuna.tsinghua.edu.cn/simple"
    if (!(Get-Command uv -ErrorAction SilentlyContinue) -and !$FoundUv) {
        Write-Host "[..] Downloading standalone uv Python manager..."
        $UvZip = Join-Path $env:TEMP "miniskydive-uv.zip"
        Invoke-WebRequest -TimeoutSec 25 -Uri "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip" -OutFile $UvZip
        Expand-Archive -Path $UvZip -DestinationPath (Join-Path $Root "runtime") -Force
        $FoundUv = Get-ChildItem -Path (Join-Path $Root "runtime") -Recurse -Filter "uv.exe" -ErrorAction SilentlyContinue | Select-Object -First 1
    }
    $UvCmd = if ($FoundUv) { $FoundUv.FullName } else { "uv" }

    & $UvCmd venv --python 3.12 (Join-Path $Root ".venv")
    if (($LASTEXITCODE -ne 0) -or !(Test-Path $VenvPy)) {
        $env:UV_PYTHON_INSTALL_MIRROR = "https://gh-proxy.com/https://github.com/astral-sh/python-build-standalone/releases/download"
        & $UvCmd venv --python 3.12 (Join-Path $Root ".venv")
        if (($LASTEXITCODE -ne 0) -or !(Test-Path $VenvPy)) {
            throw "uv Python 3.12 environment creation failed (exit $LASTEXITCODE)"
        }
    }
    & $UvCmd pip install --python $VenvPy --index-url "https://pypi.tuna.tsinghua.edu.cn/simple" -e $Root mss
    if ($LASTEXITCODE -ne 0) {
        Remove-Item Env:\UV_DEFAULT_INDEX -ErrorAction SilentlyContinue
        & $UvCmd pip install --python $VenvPy -e $Root mss
        if ($LASTEXITCODE -ne 0) {
            throw "uv pip install of MiniSkydive dependencies failed (exit $LASTEXITCODE)"
        }
    }
}

Write-Host "[..] Pre-compiling bytecode & verifying runtime imports..."
$env:PYTHONPATH = $SrcDir
& $VenvPy -m compileall -q $SrcDir 2>$null
& $VenvPy -c "import skydive_agent, uvicorn, starlette, httpx, PIL; print('MINISKYDIVE_RUNTIME_VERIFIED')"
if ($LASTEXITCODE -ne 0) {
    throw "MiniSkydive runtime import verification failed (exit $LASTEXITCODE)"
}

Set-Content -Path $ReadyStamp -Value (Get-Date -Format o)
Write-Host "[OK] MiniSkydive runtime ready!" -ForegroundColor Green
PS1

# Windowless double-click GUI App launcher (`MiniSkydive.vbs`)
cat > "$PKG/MiniSkydive.vbs" <<'VBS'
Set fso = CreateObject("Scripting.FileSystemObject")
Set sh = CreateObject("WScript.Shell")
root = fso.GetParentFolderName(WScript.ScriptFullName)
sh.CurrentDirectory = root

If fso.FileExists(root & "\MiniSkydive.exe") Then
    sh.Run """" & root & "\MiniSkydive.exe""", 0, False
    WScript.Quit 0
End If

readyStamp = root & "\.venv\.miniskydive_win_ready_v2"
py = root & "\.venv\Scripts\python.exe"

If Not fso.FileExists(readyStamp) Or Not fso.FileExists(py) Then
    rc = sh.Run("powershell.exe -NoProfile -ExecutionPolicy Bypass -File """ & root & "\runtime\bootstrap.ps1""", 1, True)
    If rc <> 0 Then
        MsgBox "MiniSkydive first-launch setup failed (exit " & rc & "). Check internet connection or run windows\install_windows.bat.", 16, "MiniSkydive"
        WScript.Quit 1
    End If
End If

sh.Run """" & py & """ -m skydive_agent.cli serve --config """ & root & "\config.toml"" --target windows --live --host 127.0.0.1 --port 8790", 0, False
WScript.Sleep 3500
sh.Run """" & py & """ """ & root & "\windows\miniskydive_win.py"" --url ws://127.0.0.1:8790/v1/session --owns-backend", 0, False
VBS

# 1-click Desktop Shortcut creator with MiniSkydive.ico
cat > "$PKG/Create Desktop Shortcut.vbs" <<'SC'
Set fso = CreateObject("Scripting.FileSystemObject")
Set sh = CreateObject("WScript.Shell")
root = fso.GetParentFolderName(WScript.ScriptFullName)
desktop = sh.SpecialFolders("Desktop")
Set lnk = sh.CreateShortcut(desktop & "\MiniSkydive.lnk")
If fso.FileExists(root & "\MiniSkydive.exe") Then
    lnk.TargetPath = root & "\MiniSkydive.exe"
Else
    lnk.TargetPath = "wscript.exe"
    lnk.Arguments = """" & root & "\MiniSkydive.vbs"""
End If
lnk.WorkingDirectory = root
lnk.IconLocation = root & "\assets\MiniSkydive.ico,0"
lnk.Description = "MiniSkydive — Real-Time Voice & Vision Desktop + Phone Agent"
lnk.Save
MsgBox "Desktop shortcut 'MiniSkydive' created!", 64, "MiniSkydive"
SC

# 1-click Android Phone Mode launcher on Windows
cat > "$PKG/Start Phone Mode (Android ADB).bat" <<'PH'
@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    powershell -NoProfile -ExecutionPolicy Bypass -File "runtime\bootstrap.ps1"
)
start "MiniSkydive-Brain-Phone" /min ".venv\Scripts\python.exe" -m skydive_agent.cli serve --config config.toml --target android --live --port 8790
timeout /t 2 /nobreak >nul
start "" "http://127.0.0.1:8790/phone"
".venv\Scripts\pythonw.exe" windows\miniskydive_win.py --url ws://127.0.0.1:8790/v1/session
PH

cat > "$PKG/Quick Start (Windows & Phone).txt" <<'TXT'
MiniSkydive for Windows 10/11 & Android Phone
=============================================

1. Double-click "MiniSkydive.vbs" to launch MiniSkydive!
   - First launch automatically sets up an isolated Python 3.12 runtime (even if Python is not installed).
   - Double-click "Create Desktop Shortcut.vbs" anytime to pin MiniSkydive to your Desktop.
2. Click the "⚙" Settings button on the bottom Floating Bar to configure:
   - Your OpenAI-compatible Vision LLM Base URL, Model ID, and API Key
   - Speech Recognition: Built-in Local SenseVoice-Small int8 (offline, no key needed) or Remote ASR API
   - Control Target: Windows Desktop OR Android Phone (USB / Wi-Fi ADB)
3. To control an Android Phone directly:
   - Enable "USB Debugging" on your Android phone and plug it in via USB (or `adb connect <ip>:5555`).
   - Switch Control Target to "Android Phone (ADB)" in Settings (or run "Start Phone Mode (Android ADB).bat").
4. Optional: Run "build_exe.bat" on Windows to compile a single-file native MiniSkydive.exe via PyInstaller.
TXT

# Convert .bat/.vbs/.ps1/.txt to Windows CRLF line endings
"$ROOT/.venv/bin/python" - "$PKG" <<'PY'
import sys
from pathlib import Path
pkg = Path(sys.argv[1])
for ext in ("*.bat", "*.vbs", "*.ps1", "*.txt"):
    for p in pkg.rglob(ext):
        data = p.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
        p.write_bytes(data)
PY

# Cross-compile native Windows x86-64 GUI executable `MiniSkydive.exe` (windowless subsystem)
if command -v go >/dev/null 2>&1; then
  echo "==> Cross-compiling native Windows x86-64 GUI launcher MiniSkydive.exe ..."
  (
    cd "$SCRIPT_DIR/launcher"
    CGO_ENABLED=0 GOOS=windows GOARCH=amd64 go build -trimpath -ldflags="-s -w -H=windowsgui" -o "$PKG/MiniSkydive.exe" ./cmd/launcher
  )
fi

rm -f "$ZIP_PATH"
(
  cd "$STAGE"
  zip -qry "$ZIP_PATH" "MiniSkydive-Windows"
)

SIZE="$(du -h "$ZIP_PATH" | awk '{print $1}')"
SHA="$(shasum -a 256 "$ZIP_PATH" | awk '{print $1}')"
echo "==> Windows portable zip ready: $ZIP_PATH ($SIZE)"
echo "    SHA-256: $SHA"

# Cross-compile single-file self-extracting native Windows x86-64 installer `MiniSkydive-Windows-x64-Setup.exe`
if command -v go >/dev/null 2>&1; then
  PAYLOAD_EMBED="$SCRIPT_DIR/launcher/cmd/installer/payload.zip"
  cp "$ZIP_PATH" "$PAYLOAD_EMBED"
  trap 'rm -f "$PAYLOAD_EMBED"; rm -rf "$STAGE"' EXIT
  (
    cd "$SCRIPT_DIR/launcher"
    CGO_ENABLED=0 GOOS=windows GOARCH=amd64 go build -tags embed_payload -trimpath -ldflags="-s -w" -o "$EXE_PATH" ./cmd/installer
    # Build host-native twin of the exact same installer binary and execute real extraction smoke test!
    CGO_ENABLED=0 go build -tags embed_payload -o "$STAGE/verify_installer_host" ./cmd/installer
  )
  VERIFY_DIR="$STAGE/extracted_verify"
  "$STAGE/verify_installer_host" --extract-to "$VERIFY_DIR"
  test -f "$VERIFY_DIR/MiniSkydive.exe"
  test -f "$VERIFY_DIR/windows/miniskydive_win.py"
  test -f "$VERIFY_DIR/assets/MiniSkydive.ico"
  test -f "$VERIFY_DIR/models/silero_vad.onnx"
  if [ "${SKYDIVE_BUNDLE_SENSEVOICE:-1}" = "1" ]; then
    test -s "$VERIFY_DIR/models/sensevoice/model.int8.onnx"
    test -s "$VERIFY_DIR/models/sensevoice/tokens.txt"
  fi
  rm -f "$PAYLOAD_EMBED"

  EXE_SIZE="$(du -h "$EXE_PATH" | awk '{print $1}')"
  EXE_SHA="$(shasum -a 256 "$EXE_PATH" | awk '{print $1}')"
  echo "==> Windows standalone Setup.exe ready: $EXE_PATH ($EXE_SIZE)"
  echo "    SHA-256: $EXE_SHA"
fi
