@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Primero ejecuta requiremtes_windows.bat
    pause
    exit /b 1
)

".venv\Scripts\python.exe" gui.py
if errorlevel 1 pause
endlocal
