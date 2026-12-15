@echo off
chcp 65001 >nul
setlocal EnableExtensions
cd /d "%~dp0"

echo ============================================================
echo   Instalador de WhisperLiveKit - Interprete EN ^<^-^> ES
echo ============================================================
echo.

set "PY_CMD="
where py >nul 2>&1
if %ERRORLEVEL%==0 (
    py -3.11 --version >nul 2>&1
    if %ERRORLEVEL%==0 set "PY_CMD=py -3.11"
)
if not defined PY_CMD (
    where python >nul 2>&1
    if %ERRORLEVEL%==0 set "PY_CMD=python"
)

if not defined PY_CMD (
    echo [ERROR] No se encontro Python 3.11+ en el sistema.
    echo Instala Python 3.11 desde https://www.python.org/downloads/ marcando "Add Python to PATH".
    pause
    exit /b 1
)

echo [1/5] Verificando version de Python...
%PY_CMD% -c "import sys; assert (3, 11) <= sys.version_info[:2] < (3, 14), f'Se requiere Python 3.11-3.13, encontrado {sys.version}'"
if errorlevel 1 (
    echo [ERROR] Se requiere Python 3.11, 3.12 o 3.13.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [2/5] Creando entorno virtual .venv...
    %PY_CMD% -m venv .venv
    if errorlevel 1 (
        echo [ERROR] No se pudo crear el entorno virtual .venv.
        pause
        exit /b 1
    )
) else (
    echo [2/5] Entorno virtual .venv ya existe.
)

set "VENV_PY=.venv\Scripts\python.exe"

echo [3/5] Actualizando pip, setuptools y wheel...
"%VENV_PY%" -m pip install --upgrade pip setuptools wheel
if errorlevel 1 (
    echo [ERROR] Fallo la actualizacion de pip/setuptools.
    pause
    exit /b 1
)

echo [4/5] Instalando PyTorch para CPU...
"%VENV_PY%" -m pip install "torch>=2.6.0" "torchaudio>=2.0.0" --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 (
    echo [ERROR] Fallo la instalacion de PyTorch CPU.
    pause
    exit /b 1
)

echo [5/5] Instalando WhisperLiveKit con soporte de Interprete...
"%VENV_PY%" -m pip install -e ".[interpreter]"
if errorlevel 1 (
    echo [ERROR] Fallo la instalacion de WhisperLiveKit [interpreter].
    pause
    exit /b 1
)

echo.
echo Verificando modulos instalados...
"%VENV_PY%" -c "import whisperlivekit.interpreter, faster_whisper, sherpa_onnx, nllw, sentencepiece, sacremoses, pyaudiowpatch, onnxruntime; print('Verificacion exitosa!')"
if errorlevel 1 (
    echo [ERROR] Algunos modulos no pudieron importarse correctamente.
    pause
    exit /b 1
)

echo [6/6] Creando acceso directo en el Escritorio...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$desktop = [Environment]::GetFolderPath('Desktop'); $lnk = Join-Path $desktop 'Interprete EN-ES.lnk'; $ws = New-Object -ComObject WScript.Shell; $sc = $ws.CreateShortcut($lnk); $sc.TargetPath = (Join-Path $PWD '.venv\Scripts\pythonw.exe'); $sc.Arguments = '-m whisperlivekit.interpreter.launcher'; $sc.WorkingDirectory = $PWD.Path; $sc.Description = 'Interpret-AtEase - Interprete en tiempo real EN <-> ES'; $ico = Join-Path $PWD 'packaging\assets\interpret_atease.ico'; if (Test-Path $ico) { $sc.IconLocation = \"$ico,0\" } elseif (Test-Path \"$env:SystemRoot\System32\SndVol.exe\") { $sc.IconLocation = \"$env:SystemRoot\System32\SndVol.exe,0\" }; $sc.Save(); Write-Host ('Acceso directo creado: ' + $lnk)"
if errorlevel 1 (
    echo [AVISO] No se pudo crear el acceso directo en el Escritorio automaticamente.
)

echo.
echo ============================================================
echo   Instalacion completada correctamente!
echo   Se creo "Interprete EN-ES" en tu Escritorio (o usa iniciar_interprete.bat).
echo   Se abre como app sin barra de direcciones y se apaga al cerrar la ventana.
echo   (La primera vez que pulses Iniciar en modo Local,
echo    descargara los modelos una sola vez y luego sera offline.)
echo ============================================================
pause
exit /b 0
