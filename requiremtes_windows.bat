@echo off
setlocal EnableExtensions
cd /d "%~dp0"

set "PY=python"
%PY% --version >nul 2>nul
if errorlevel 1 (
    set "PY=py -3"
    %PY% --version >nul 2>nul
    if errorlevel 1 (
        echo [ERROR] Python no encontrado. Instala Python 3.12 o superior.
        pause
        exit /b 1
    )
)

%PY% -c "import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)"
if errorlevel 1 (
    echo [ERROR] Se requiere Python 3.12 o superior.
    %PY% --version
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo Creando entorno virtual en .venv ...
    %PY% -m venv .venv
    if errorlevel 1 (
        echo [ERROR] No se pudo crear el entorno virtual.
        pause
        exit /b 1
    )
)

set "VENV_PY=.venv\Scripts\python.exe"

echo Actualizando pip ...
"%VENV_PY%" -m pip install --upgrade pip
if errorlevel 1 (
    echo [ERROR] No se pudo actualizar pip.
    pause
    exit /b 1
)

echo Instalando dependencias ...
"%VENV_PY%" -m pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] No se pudieron instalar las dependencias.
    pause
    exit /b 1
)

"%VENV_PY%" -c "import numpy, matplotlib; print('numpy', numpy.__version__); print('matplotlib', matplotlib.__version__)"
if errorlevel 1 (
    echo [ERROR] Las dependencias no se importan correctamente.
    pause
    exit /b 1
)

"%VENV_PY%" -c "import tkinter; print('tkinter', tkinter.TkVersion)"
if errorlevel 1 (
    echo [ADVERTENCIA] Tu Python no incluye Tkinter; la GUI no funcionara.
    echo El CLI seguira funcionando.
)

echo.
echo Entorno listo. Usa run.bat o run_gui.bat.
pause
exit /b 0
