====================================================================
  Interpret-AtEase — Intérprete EN ⇄ ES en Tiempo Real (Windows)
====================================================================

Gracias por descargar Interpret-AtEase. Esta aplicación ofrece
subtítulos instantáneos y traducción bidireccional Inglés ⇄ Español
en tiempo real (100% local y gratis, con Refuerzo IA opcional).

--------------------------------------------------------------------
1. CÓMO INSTALAR O EJECUTAR
--------------------------------------------------------------------

A) Si descargaste el instalador: Interpret-AtEase-Setup.exe
   1. Haz doble clic en "Interpret-AtEase-Setup.exe".
   2. Si Windows muestra el aviso de SmartScreen ("Windows protegió su PC"):
      haz clic en "Más información" y luego en "Ejecutar de todas formas".
   3. Sigue el asistente ("Siguiente" -> "Instalar").
   4. Al finalizar se creará el acceso directo "Interpret-AtEase" en el
      Escritorio y en el Menú Inicio. No requiere permisos de administrador.

B) Si descargaste la versión portable: Interpret-AtEase-Portable-Win64.zip
   1. IMPORTANTE: Extrae (descomprime) TODO el contenido del archivo .zip
      en una carpeta fija de tu PC (por ejemplo: C:\Interpret-AtEase).
      * No abras el programa directamente desde dentro del .zip.
      * Evita carpetas sincronizadas por OneDrive para mejor velocidad.
   2. Abre la carpeta extraída y haz doble clic en "Interpret-AtEase.exe".
   3. Si deseas un acceso directo en tu Escritorio: clic derecho sobre
      "Interpret-AtEase.exe" -> Enviar a -> Escritorio (crear acceso directo).

--------------------------------------------------------------------
2. PRIMER USO Y DESCARGA DE MODELOS (ÚNICA VEZ)
--------------------------------------------------------------------
* Al abrir la aplicación se abrirá una ventana limpia tipo escritorio
  (usa Chrome o Edge si está instalado; al cerrar la ventana se apaga
  automáticamente el motor para no consumir CPU en segundo plano).
* La PRIMERA vez que pulses "Iniciar" en modo Local Streaming, el
  programa descargará automáticamente el paquete único de modelos
  (~297 MB) desde GitHub Releases y lo guardará en:
    %LOCALAPPDATA%\WhisperLiveKit\models
* A partir de ese momento funcionará 100% offline y gratis.

USO SIN INTERNET DESDE EL DÍA 1 (OPCIONAL):
  Si necesitas usar la app en una PC sin conexión a internet ni la
  primera vez, descarga "models-pack-v1.zip" desde la página de
  Releases, descomprímelo creando la carpeta "models" (con las
  subcarpetas zipformer-en, zipformer-es y ct2_opus_mt adentro) y
  colócala junto a "Interpret-AtEase.exe".

--------------------------------------------------------------------
3. REQUISITOS Y CONFIGURACIÓN RECOMENDADA
--------------------------------------------------------------------
* Sistema: Windows 10 / 11 (64 bits).
* Audio de llamadas: Selecciona "Audio de la llamada (Página web /
  Navegador)" o "Ambos (Llamada + Micrófono)" arriba en la barra.
* Refuerzo IA (opcional): En "Config" puedes ingresar tu clave gratuita
  de Groq y/o Gemini, pulsar "Probar APIs" y luego "Guardar
  configuración". El texto clínico se anonimiza antes de enviarse.

--------------------------------------------------------------------
4. DÓNDE SE GUARDAN TUS DATOS Y LOGS
--------------------------------------------------------------------
Tu configuración, claves API, memoria de frases aprobadas, glosario
y registro técnico (logs rotativos sin audio ni texto de pacientes)
se guardan en tu PC dentro de:
  %LOCALAPPDATA%\WhisperLiveKit
  (Archivo de log: %LOCALAPPDATA%\WhisperLiveKit\interpreter.log)

Actualizar o reinstalar la app no borra tu configuración ni lo aprendido.

Repositorio oficial y actualizaciones:
  https://github.com/adandavid98/Interpret-AtEase
====================================================================
