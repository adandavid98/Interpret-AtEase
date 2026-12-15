param(
    [switch]$SkipVenvInstall,
    [switch]$SkipModelsPack
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

Write-Host "=== Interpret-AtEase Option B Build ==="
Write-Host "Repo: $RepoRoot"

$VenvBuild = Join-Path $RepoRoot ".venv-build"
$PyExe = Join-Path $VenvBuild "Scripts\python.exe"

if (-not (Test-Path $PyExe)) {
    Write-Host "[1/5] Creando entorno limpio .venv-build (sin torch)..."
    $basePy = $null
    if (Get-Command py -ErrorAction SilentlyContinue) {
        try { py -3.11 --version | Out-Null; if ($LASTEXITCODE -eq 0) { $basePy = "py -3.11" } } catch {}
    }
    if (-not $basePy -and (Get-Command python -ErrorAction SilentlyContinue)) {
        $basePy = "python"
    }
    if (-not $basePy) { throw "No se encontro Python 3.11+ para crear .venv-build" }
    Invoke-Expression "$basePy -m venv `"$VenvBuild`""
}

if (-not $SkipVenvInstall) {
    Write-Host "[2/5] Instalando dependencias livianas (sin torch / faster-whisper)..."
    & $PyExe -m pip install --upgrade pip setuptools wheel
    if ($LASTEXITCODE -ne 0) { throw "Fallo pip upgrade" }
    & $PyExe -m pip install -r (Join-Path $PSScriptRoot "requirements-portable.txt")
    if ($LASTEXITCODE -ne 0) { throw "Fallo instalacion de requirements-portable.txt" }
    & $PyExe -m pip install --no-deps -e $RepoRoot
    if ($LASTEXITCODE -ne 0) { throw "Fallo instalacion editable sin deps de whisperlivekit" }
}

Write-Host "[3/5] Compilando Interpret-AtEase.exe con PyInstaller..."
$PyiWork = Join-Path $env:LOCALAPPDATA "WhisperLiveKit\pyi_work"
$PyiDist = Join-Path $env:LOCALAPPDATA "WhisperLiveKit\pyi_dist"
& $PyExe -m PyInstaller --noconfirm --clean --workpath "$PyiWork" --distpath "$PyiDist" (Join-Path $PSScriptRoot "interpret_atease.spec")
if ($LASTEXITCODE -ne 0) { throw "Fallo PyInstaller" }

$BuiltAppDir = Join-Path $PyiDist "Interpret-AtEase"
Copy-Item (Join-Path $PSScriptRoot "README.txt") (Join-Path $BuiltAppDir "README.txt") -Force

$AppDir = Join-Path $RepoRoot "dist\Interpret-AtEase"
New-Item -ItemType Directory -Path $AppDir -Force | Out-Null
robocopy "$BuiltAppDir" "$AppDir" /MIR /NFL /NDL /NJH /NJS /R:3 /W:1 | Out-Null
if ($LASTEXITCODE -ge 8) { throw "Fallo copiando dist\Interpret-AtEase (robocopy=$LASTEXITCODE)" }

$PortableZip = Join-Path $RepoRoot "dist\Interpret-AtEase-Portable-Win64.zip"
if (Test-Path $PortableZip) { Remove-Item $PortableZip -Force }

Write-Host "[4/5] Generando paquete portable ZIP y Setup.exe..."
& $PyExe -c @"
import zipfile
from pathlib import Path
src = Path(r'$BuiltAppDir')
dst = Path(r'$PortableZip')
with zipfile.ZipFile(dst, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
    for p in src.rglob('*'):
        if p.is_file():
            zf.write(p, Path('Interpret-AtEase') / p.relative_to(src))
print(f'PORTABLE_ZIP_MB={dst.stat().st_size / (1024*1024):.1f}')
"@
if ($LASTEXITCODE -ne 0) { throw "Fallo creando ZIP portable" }

$InnoExe = @("C:\Program Files (x86)\Inno Setup 6\ISCC.exe", "C:\Program Files\Inno Setup 6\ISCC.exe") | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $InnoExe) { throw "No se encontro Inno Setup 6 (ISCC.exe)" }
& $InnoExe "/DAppSourceDir=$BuiltAppDir" (Join-Path $PSScriptRoot "Interpret-AtEase.iss")
if ($LASTEXITCODE -ne 0) { throw "Fallo Inno Setup" }

if (-not $SkipModelsPack) {
    Write-Host "[5/5] Empaquetando models-pack-v1.zip para GitHub Releases (models-v1)..."
    $ModelsZip = Join-Path $RepoRoot "dist\models-pack-v1.zip"
    if (Test-Path $ModelsZip) { Remove-Item $ModelsZip -Force }
    & $PyExe -c @"
import os, zipfile
os.environ['HF_HUB_DISABLE_XET'] = '1'
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
from pathlib import Path
import huggingface_hub

patterns = ['encoder.onnx', 'decoder.onnx', 'joiner.onnx', 'tokens.txt']
en_dir = Path(huggingface_hub.snapshot_download('csukuangfj/sherpa-onnx-streaming-zipformer-en-kroko-2025-08-06', allow_patterns=patterns))
es_dir = Path(huggingface_hub.snapshot_download('csukuangfj/sherpa-onnx-streaming-zipformer-es-kroko-2025-08-06', allow_patterns=patterns))
opus_dir = Path(os.environ['LOCALAPPDATA']) / 'WhisperLiveKit' / 'ct2_opus_mt'
assert (opus_dir / 'en-es' / 'model.bin').is_file() and (opus_dir / 'es-en' / 'model.bin').is_file(), f'Missing ct2_opus_mt in {opus_dir}'

dst = Path(r'$ModelsZip')
with zipfile.ZipFile(dst, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
    for f in patterns:
        zf.write(en_dir / f, Path('zipformer-en') / f)
        zf.write(es_dir / f, Path('zipformer-es') / f)
    for p in opus_dir.rglob('*'):
        if p.is_file():
            zf.write(p, Path('ct2_opus_mt') / p.relative_to(opus_dir))
print(f'MODELS_PACK_ZIP_MB={dst.stat().st_size / (1024*1024):.1f}')
"@
    if ($LASTEXITCODE -ne 0) { throw "Fallo empaquetando models-pack-v1.zip" }
}

Write-Host "=== COMPILACION COMPLETA ==="
Get-ChildItem (Join-Path $RepoRoot "dist") | ForEach-Object {
    if ($_.PSIsContainer) {
        $mb = [math]::Round(((Get-ChildItem $_.FullName -Recurse -File | Measure-Object Length -Sum).Sum) / 1MB, 1)
        Write-Host ("DIR  {0,-35} {1,6} MB" -f $_.Name, $mb)
    } else {
        $mb = [math]::Round($_.Length / 1MB, 1)
        Write-Host ("FILE {0,-35} {1,6} MB" -f $_.Name, $mb)
    }
}
