@echo off
chcp 65001 >nul
setlocal EnableExtensions
cd /d "%~dp0"

if not exist ".venv\Scripts\pythonw.exe" (
    echo [ERROR] No se encontro el entorno virtual .venv.
    echo Ejecuta primero "instalar_interprete.bat".
    pause
    exit /b 1
)

start "" ".venv\Scripts\pythonw.exe" -m whisperlivekit.interpreter.launcher
exit /b 0
