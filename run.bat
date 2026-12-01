@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Primero ejecuta requiremtes_windows.bat
    pause
    exit /b 1
)

if "%~1"=="" (
    ".venv\Scripts\python.exe" cli.py gr24.tsp --opt gr24.opt.tour
) else (
    ".venv\Scripts\python.exe" cli.py %*
)
endlocal
