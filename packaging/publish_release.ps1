param(
    [Parameter(Mandatory = $true)]
    [string]$Tag,

    [string]$Title = "",
    [string]$Notes = "",
    [string]$Repo = "adandavid98/Interpret-AtEase",
    [string]$Target = "main",
    [switch]$Build,
    [switch]$ModelsPack,
    [switch]$Prerelease,
    [switch]$NotLatest,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

function Resolve-GhExe {
    $cmd = Get-Command gh -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $roots = @($env:ProgramFiles, ${env:ProgramFiles(x86)}, $(if ($env:LOCALAPPDATA) { Join-Path $env:LOCALAPPDATA "Programs" })) |
        Where-Object { $_ }
    $found = $roots |
        ForEach-Object { Join-Path $_ "GitHub CLI\gh.exe" } |
        Where-Object { Test-Path $_ } |
        Select-Object -First 1
    if ($found) { return $found }
    throw "No se encontro GitHub CLI (gh). Instalalo con: winget install --id GitHub.cli -e"
}

$GhExe = Resolve-GhExe

if ($Build) {
    Write-Host "[1/3] Compilando paquetes en dist\..."
    $buildArgs = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", (Join-Path $PSScriptRoot "build_release.ps1"), "-SkipVenvInstall")
    if (-not $ModelsPack) {
        $buildArgs += "-SkipModelsPack"
    }
    if ($DryRun) {
        Write-Host "DRY-RUN: powershell $($buildArgs -join ' ')"
    } else {
        & powershell @buildArgs
        if ($LASTEXITCODE -ne 0) { throw "Fallo la compilacion en build_release.ps1" }
    }
}

$DistDir = Join-Path $RepoRoot "dist"
if ($ModelsPack) {
    $Assets = @((Join-Path $DistDir "models-pack-v1.zip"))
    if (-not $Title) { $Title = "Modelos locales $Tag" }
    if (-not $Notes) {
        $Notes = "Paquete unico de modelos locales sin conexion para Interpret-AtEase (Zipformer streaming EN/ES + Opus-MT int8 + Silero VAD). Descargado automaticamente una sola vez por la aplicacion."
    }
    $IsLatestFlag = "--latest=false"
} else {
    $Assets = @(
        (Join-Path $DistDir "Interpret-AtEase-Setup.exe"),
        (Join-Path $DistDir "Interpret-AtEase-Portable-Win64.zip")
    )
    if (-not $Title) { $Title = "Interpret-AtEase $Tag" }
    if (-not $Notes) {
        $Notes = @"
## Interpret-AtEase $Tag (Windows 64-bit — Opcion B Liviana)

Interprete bilingue en tiempo real (Ingles <-> Espanol) con captura de audio del sistema (WASAPI loopback) + microfono, subtitulos en streaming palabra por palabra con Zipformer y traduccion local instantanea (Opus-MT int8) o refuerzo IA opcional con anonimizacion (Groq / Gemini).

### Que descargar
- **``Interpret-AtEase-Setup.exe``** (recomendado): instalador estandar para Windows con accesos directos en Escritorio y Menu Inicio (no requiere permisos de administrador).
- **``Interpret-AtEase-Portable-Win64.zip``**: version portable; descomprime en una carpeta fija y ejecuta ``Interpret-AtEase.exe``.
"@
    }
    $IsLatestFlag = if ($NotLatest -or $Prerelease) { "--latest=false" } else { "--latest" }
}

foreach ($asset in $Assets) {
    if (-not (Test-Path $asset)) {
        throw "No se encontro el archivo requerido: $asset (ejecuta primero con -Build o packaging\build_release.ps1)"
    }
}

Write-Host "[2/3] Verificando sesion en GitHub CLI ($($GhExe))..."
if (-not $DryRun) {
    & $GhExe auth status --hostname github.com
    if ($LASTEXITCODE -ne 0) {
        throw "GitHub CLI no tiene sesion activa. Ejecuta una vez: `"$GhExe`" auth login -h github.com -p https -w"
    }
}

Write-Host "[3/3] Publicando Release '$Tag' en $Repo..."
if ($DryRun) {
    Write-Host "DRY-RUN: gh release create/upload $Tag ($Title) [$IsLatestFlag]"
    $Assets | ForEach-Object {
        $mb = [math]::Round((Get-Item $_).Length / 1MB, 1)
        Write-Host ("  - {0} ({1} MB)" -f $_, $mb)
    }
    exit 0
}

& $GhExe release view $Tag --repo $Repo *> $null
$releaseExists = ($LASTEXITCODE -eq 0)

if ($releaseExists) {
    Write-Host "El Release '$Tag' ya existe; actualizando archivos adjuntos (--clobber)..."
    & $GhExe release upload $Tag @Assets --repo $Repo --clobber
    if ($LASTEXITCODE -ne 0) { throw "Fallo gh release upload para '$Tag'" }
} else {
    $createArgs = @(
        "release", "create", $Tag
    ) + $Assets + @(
        "--repo", $Repo,
        "--target", $Target,
        "--title", $Title,
        "--notes", $Notes,
        $IsLatestFlag
    )
    if ($Prerelease) { $createArgs += "--prerelease" }
    & $GhExe @createArgs
    if ($LASTEXITCODE -ne 0) { throw "Fallo gh release create para '$Tag'" }
}

Write-Host "=== RELEASE '$Tag' PUBLICADO EN https://github.com/$Repo/releases/tag/$Tag ==="
