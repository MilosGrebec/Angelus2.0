@echo off
setlocal
cd /d "%~dp0"
where uv >nul 2>&1
if errorlevel 1 (
    echo Install uv first: https://docs.astral.sh/uv/getting-started/installation/
    pause
    exit /b 1
)
uv run --locked python run_angelus.py %*
if errorlevel 1 (
    pause
    exit /b 1
)
