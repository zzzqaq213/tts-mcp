@echo off
setlocal
cd /d "%~dp0"

set HF_ENDPOINT=https://hf-mirror.com
set HF_HOME=%~dp0models\hf_home
set HF_HUB_DISABLE_XET=1
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
set HF_HUB_DOWNLOAD_TIMEOUT=60
set MPLCONFIGDIR=%~dp0mplconfig

echo ==============================================
echo   TTS MCP Server
echo   Port 8765  ^|  MCP: /mcp  ^|  TTS: /tts
echo   Stop: press Ctrl+C or close this window
echo ==============================================
echo.

netstat -ano | findstr ":8765" | findstr "LISTENING" >nul 2>&1
if not errorlevel 1 (
    echo [WARNING] Port 8765 is already in use.
    echo            Another instance may already be running.
    echo.
)

.venv\Scripts\python.exe server.py
set _code=%errorlevel%

echo.
echo ==============================================
echo   Server exited (exit code %_code%)
echo   If you see errors above, copy them to me.
echo ==============================================
pause
