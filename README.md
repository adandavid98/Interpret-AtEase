# Interpret-AtEase

> 🌐 **Página oficial y descarga directa:** **[interpretatease.vercel.app](https://interpretatease.vercel.app)**

**Intérprete bilingüe en tiempo real (Inglés ⇄ Español)** diseñado para intérpretes médicos, legales, escolares, de enfermería, emergencias 911 y seguros en Estados Unidos.

Captura directamente el audio de tus llamadas web o apps en Windows (WASAPI loopback + micrófono) y muestra subtítulos en streaming palabra por palabra con traducción simultánea en pantalla dividida — **100% local y gratuito**, con **Refuerzo IA** selectivo opcional (Groq / Gemini) y memoria adaptativa.

---

## Características principales

- **Subtítulos en vivo palabra por palabra (`Zipformer` streaming EN ⇄ ES):** sin esperar a que termine el bloque para leer.
- **Traducción desacoplada en tiempo real (`Opus-MT int8` / `NLLB int8`):** corre en paralelo sin frenar los subtítulos y funciona **100% offline y gratis**.
- **Captura directa del audio de llamadas en Windows:** selecciona el navegador o llamada web sin cables virtuales ni extensiones externas.
- **Especializado para intérpretes profesionales:**
  - Comprensión automática de terminología médica, legal, seguros, enfermería, salud mental, escuela y 911.
  - **Dialectos y jergas hispanas:** normalización y contexto para expresiones de México, Centroamérica, Caribe, Región Andina, Cono Sur y Spanglish de EE. UU. (*gripa, calentura, panza/guata, aseguranza, biles, guagua, aliviarse*, etc.).
  - **Glosario farmacéutico y reparación fonética:** corrige errores comunes de voz en nombres de medicamentos (*paracetamol, acetaminophen, ibuprofen, amoxicillin, omeprazole, metformin*, etc.).
- **Refuerzo IA opcional con anonimización (HIPAA-conscious):** enmascara teléfonos, fechas, correos e IDs antes de consultar Groq o Gemini.
- **Memoria adaptativa local (SQLite + FTS5):** aprueba (`✓`), marca (`⚑`), edita con doble clic subtítulos o traducciones, y exporta la sesión a `.txt`.
- **Logs rotativos de diagnóstico:** guarda eventos técnicos en `%LOCALAPPDATA%\WhisperLiveKit\interpreter.log` (máx. 2 MB × 3 respaldos, sin almacenar conversaciones ni PHI).

---

## Descarga e instalación en Windows (Opción B — Liviana)

Descarga desde la pestaña **[Releases](https://github.com/adandavid98/Interpret-AtEase/releases)**:

1. **`Interpret-AtEase-Setup.exe`** *(recomendado, ~109 MB)*: instalador estándar con accesos directos en Escritorio y Menú Inicio (no requiere permisos de administrador).
2. **`Interpret-AtEase-Portable-Win64.zip`** *(~161 MB)*: descomprime en una carpeta fija (ej. `C:\Interpret-AtEase`) y ejecuta `Interpret-AtEase.exe`.

> La primera vez que pulses **Iniciar** en modo Local Streaming, la aplicación descargará automáticamente `models-pack-v1.zip` (~297 MB) desde GitHub Releases a `%LOCALAPPDATA%\WhisperLiveKit\models`. Después funcionará 100% sin internet.

---

## Compilar desde código fuente (Windows)

```powershell
# 1. Instalar dependencias de compilación sin PyTorch y generar dist/
powershell -NoProfile -ExecutionPolicy Bypass -File packaging\build_release.ps1

# 2. Publicar un nuevo Release desde la terminal (requiere GitHub CLI `gh` autenticado)
powershell -NoProfile -ExecutionPolicy Bypass -File packaging\publish_release.ps1 -Tag v1.0.1
```

O para ejecutarlo directo en desarrollo local:
```bat
instalar_interprete.bat
iniciar_interprete.bat
```

---

## Créditos y Licencia

Basado en [WhisperLiveKit](https://github.com/QuentinFuxa/WhisperLiveKit) de Quentin Fuxa, distribuido bajo licencia **Apache License 2.0** ([LICENSE](LICENSE)).
