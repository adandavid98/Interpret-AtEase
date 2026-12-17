(() => {
  const OWNER_REPO = "adandavid98/Interpret-AtEase";
  const FALLBACK_SETUP = `https://github.com/${OWNER_REPO}/releases/latest/download/Interpret-AtEase-Setup.exe`;
  const FALLBACK_PORTABLE = `https://github.com/${OWNER_REPO}/releases/latest/download/Interpret-AtEase-Portable-Win64.zip`;
  const FALLBACK_MODELS = `https://github.com/${OWNER_REPO}/releases/download/models-v1/models-pack-v1.zip`;

  const I18N = {
    es: {
      nav_features: "Funciones",
      nav_domains: "Especialidades",
      nav_downloads: "Descargas",
      nav_quickstart: "Cómo empezar",
      nav_faq: "FAQ",
      theme_light: "Claro",
      theme_dark: "Oscuro",
      nav_cta: "Descargar .exe",
      hero_badge: "v1.1.0 · Windows 64-bit · 100% Local y Gratis",
      hero_title_html: 'Intérprete <span class="gradient-text">Inglés ⇄ Español</span> en tiempo real, palabra por palabra.',
      hero_sub:
        "Diseñado para intérpretes profesionales de llamadas médicas, legales, escolares, enfermería, seguros y 911 en EE. UU. Captura directamente el audio de tu navegador o app de llamadas en Windows y muestra subtítulos y traducción en pantalla dividida sin costo por horas.",
      cta_setup: "Descargar Instalador (.exe)",
      cta_portable: "Versión Portable (.zip)",
      trust_1: "100% offline tras el primer inicio",
      trust_2: "Apto HIPAA (anonimización PII)",
      trust_3: "Sin cables virtuales ni Python",
      demo_replay: "↻ Repetir demo",
      demo_profile: "Perfil: Auto (Médico / Farmacia)",
      m1_lbl: "Streaming Zipformer palabra por palabra",
      m2_lbl: "Términos médicos, dialectos y medicamentos",
      m3_lbl: "Sin límites de horas en turnos de 8h+",
      m4_lbl: "100% local o refuerzo IA con PII enmascarado",
      feat_eyebrow: "ARQUITECTURA PARA INTÉRPRETES",
      feat_title: "Todo pensado para responder al instante en llamadas reales",
      feat_sub:
        "Sin esperas de bloques largos ni latencia acumulada al final del turno. Subtítulos y traducción corren desacoplados para mantener el ritmo de una conversación médica o legal.",
      f1_t: "Subtítulos streaming sin cortes",
      f1_d: "Doble decodificador Zipformer EN/ES con pausa inteligente de idioma para ahorrar CPU y capturar frases o disclaimers médicos completos.",
      f2_t: "Captura directa de llamadas web",
      f2_d: "Escucha el audio de tu navegador o app en Windows mediante WASAPI loopback + tu micrófono, sin instalar VB-Cable ni extensiones.",
      f3_t: "Refuerzo IA selectivo y anónimo",
      f3_d: "Activa Groq o Gemini solo como respaldo manteniendo el motor local principal. Enmascara nombres, teléfonos, fechas e IDs antes de enviar texto.",
      f4_t: "Memoria adaptativa en vivo",
      f4_d: "Aprueba (✓), marca (⚑) o edita con doble clic tanto el subtítulo original como la traducción en SQLite + FTS5 y exporta la sesión a .txt.",
      f5_t: "App Studio sin distracciones",
      f5_d: "Se abre como ventana dedicada desde tu escritorio, con vista Lado a Lado o por Hablantes, modo Claro/Oscuro y tamaño de fuente ajustable.",
      f6_t: "Logs rotativos sin PHI",
      f6_d: "Diagnóstico técnico automático en %LOCALAPPDATA%\\WhisperLiveKit\\interpreter.log (2 MB × 3 respaldos) sin almacenar conversaciones privadas.",
      dom_eyebrow: "COBERTURA ESPECIALIZADA",
      dom_title: "Detección automática del contexto de la llamada",
      dom_sub:
        "No necesitas cambiar perfiles manualmente al contestar: el sistema identifica automáticamente la terminología según avanza la conversación.",
      d1_t: "Consultas médicas y síntomas",
      d1_d: "Diagnósticos, alergias, dosis, signos vitales, consentimientos y procedimientos clínicos.",
      d2_t: "Enfermería y farmacia",
      d2_d: "Posología, vías de administración, efectos secundarios y altas hospitalarias.",
      d3_t: "Emergencias 911 y despacho",
      d3_d: "Respuestas rápidas ante urgencias médicas, ubicación, respiración y primeros auxilios.",
      d4_t: "Tribunales y audiencias legales",
      d4_d: "Juramentos, mociones, derechos, citaciones y términos procesales en corte.",
      d5_t: "Consejería escolar y IEP",
      d5_d: "Evaluaciones académicas, educación especial, reuniones de padres y conducta.",
      d6_t: "Seguros médicos y reclamos",
      d6_d: "Deducibles, copagos, autorizaciones previas, cobertura y facturación.",
      dial_eyebrow: "HISPANOPARLANTE REAL + FARMACOLOGÍA",
      dial_title: "Comprende dialectos latinos y repara medicamentos",
      dial_sub:
        "Normalización panhispánica integrada para México, Centroamérica, Caribe, Andina, Cono Sur y Spanglish de EE. UU., más corrector fonético de fármacos.",
      dl_eyebrow: "DESCARGA DIRECTA DESDE GITHUB RELEASES",
      dl_title: "Elige tu formato para Windows 10 / 11 (64-bit)",
      dl_sub:
        "Todos los botones descargan los binarios oficiales directamente desde GitHub Releases sin intermediarios ni Python requerido.",
      dl_latest_lbl: "Última versión estable · Repositorio adandavid98/Interpret-AtEase",
      dl_all_releases: "Ver historial de Releases en GitHub →",
      dl_rec: "RECOMENDADO · INSTALADOR",
      dl1_l1: "Instalador nativo de Windows sin permisos de administrador.",
      dl1_l2: "Crea accesos directos en Escritorio y Menú Inicio con icono oficial.",
      dl1_l3: "Incluye README.txt y desinstalador limpio.",
      dl1_btn: "Descargar Instalador (.exe)",
      dl_port: "PORTABLE · SIN INSTALAR",
      dl2_l1: "Ideal para USB o llevar a otra PC sin instalador.",
      dl2_l2: "Descomprime en una carpeta fija (ej. C:\\Interpret-AtEase).",
      dl2_l3: "Ejecuta Interpret-AtEase.exe directo; incluye README.txt.",
      dl2_btn: "Descargar Portable (.zip)",
      dl_mod: "MODELOS OFFLINE · AUTOMÁTICO",
      dl3_l1: "No hace falta bajarlo manualmente: la app lo descarga sola la 1ª vez que pulsas Iniciar.",
      dl3_l2: "Se guarda una única vez en %LOCALAPPDATA%\\WhisperLiveKit\\models.",
      dl3_l3: "Usa este enlace directo solo si deseas copiarlo manualmente a una PC sin internet.",
      dl3_btn: "Descargar Pack de Modelos",
      short_lbl: "Enlaces cortos directos en Vercel:",
      qs_eyebrow: "EN MENOS DE 2 MINUTOS",
      qs_title: "Cómo empezar a interpretar hoy",
      s1_t: "Descarga e instala",
      s1_d: "Ejecuta Interpret-AtEase-Setup.exe (o descomprime la versión portable) y abre el acceso directo Interpret-AtEase.",
      s2_t: "Pulsa Iniciar una vez",
      s2_d: "En el primer arranque en modo Local Streaming descargará models-pack-v1.zip una única vez; luego abrirá instantáneo sin internet.",
      s3_t: "Atiende tus llamadas en vivo",
      s3_d: "Selecciona el audio del navegador o micrófono y lee subtítulos + traducción en tiempo real mientras apruebas o editas términos.",
      faq_title: "Preguntas frecuentes",
      q1: "¿De verdad funciona 100% gratis y sin internet durante un turno de 8 horas?",
      a1: "Sí. Tras descargar los modelos locales una sola vez (o automáticamente en el primer inicio), tanto la transcripción con Zipformer como la traducción con Opus-MT int8 corren localmente en tu CPU sin cuotas ni límite de minutos.",
      q2: "¿Se descargan los modelos cada vez que abro la aplicación?",
      a2: "No. Se descargan una única vez a %LOCALAPPDATA%\\WhisperLiveKit\\models. En los siguientes inicios verifica los archivos locales y arranca directo offline.",
      q3: "¿Qué pasa con la privacidad (HIPAA) si activo el Refuerzo IA opcional?",
      a3: "El modo predeterminado es 100% local y nunca envía audio ni texto fuera de tu PC. Si decides activar Refuerzo IA (Groq o Gemini API), el sistema nunca envía audio y anonimiza automáticamente teléfonos, fechas, correos e identificadores antes de enviar texto.",
      q4: "¿Por qué Windows Defender / SmartScreen puede mostrar un aviso al ejecutar el .exe?",
      a4: 'Como proyecto de código abierto sin certificado comercial de pago, Windows SmartScreen puede mostrar "Windows protegió su PC". Puedes hacer clic en "Más información" → "Ejecutar de todas formas", o revisar todo el código y compilación en GitHub.',
      foot_lic: "Código abierto Apache-2.0 basado en WhisperLiveKit",
      toast_dl: "Iniciando descarga directa desde GitHub Releases...",
      back_top: "Volver arriba"
    },
    en: {
      nav_features: "Features",
      nav_domains: "Specialties",
      nav_downloads: "Downloads",
      nav_quickstart: "Quick Start",
      nav_faq: "FAQ",
      theme_light: "Light",
      theme_dark: "Dark",
      nav_cta: "Download .exe",
      hero_badge: "v1.1.0 · Windows 64-bit · 100% Local & Free",
      hero_title_html: 'Real-time <span class="gradient-text">English ⇄ Spanish</span> interpreter, word by word.',
      hero_sub:
        "Built for US medical, legal, school, nursing, insurance, and 911 interpreters. Captures browser or desktop call audio directly on Windows and displays split-screen live captions + translation with zero per-minute cost.",
      cta_setup: "Download Installer (.exe)",
      cta_portable: "Portable Version (.zip)",
      trust_1: "100% offline after first launch",
      trust_2: "HIPAA-conscious (PII masking)",
      trust_3: "No virtual cables or Python needed",
      demo_replay: "↻ Replay demo",
      demo_profile: "Profile: Auto (Medical / Pharmacy)",
      m1_lbl: "Word-by-word Zipformer streaming",
      m2_lbl: "Medical, dialect & medication terms",
      m3_lbl: "Unlimited hours on 8h+ shifts",
      m4_lbl: "100% local or anonymized AI boost",
      feat_eyebrow: "ENGINEERED FOR INTERPRETERS",
      feat_title: "Designed to respond instantly during live calls",
      feat_sub:
        "No frozen sentence blocks or lag piling up at the end of a call. Captions and translations run decoupled to keep pace with real clinical and legal conversations.",
      f1_t: "Continuous streaming captions",
      f1_d: "Dual EN/ES Zipformer decoders with smart language locking save CPU while capturing long medical disclaimers without mid-sentence cutoffs.",
      f2_t: "Direct browser call capture",
      f2_d: "Captures Windows system/browser audio via WASAPI loopback plus your microphone — no VB-Cable or browser extensions required.",
      f3_t: "Selective anonymized AI boost",
      f3_d: "Optionally pair Groq or Gemini behind the local engine. Names, phone numbers, dates, emails, and IDs are masked before text leaves your PC.",
      f4_t: "Adaptive live memory",
      f4_d: "Approve (✓), flag (⚑), or double-click edit both original captions and translations in SQLite + FTS5, and export clean .txt transcripts.",
      f5_t: "Distraction-free Studio UI",
      f5_d: "Launches as a dedicated desktop app window with Side-by-Side or Speaker Split views, Light/Dark themes, and adjustable font sizing.",
      f6_t: "HIPAA-safe rotating logs",
      f6_d: "Technical diagnostics rotate cleanly in %LOCALAPPDATA%\\WhisperLiveKit\\interpreter.log (2 MB × 3 backups) with zero PHI or call transcripts stored.",
      dom_eyebrow: "DOMAIN INTELLIGENCE",
      dom_title: "Automatic call-context adaptation",
      dom_sub:
        "No manual profile switching when answering a call: terminology rules adapt automatically as soon as speech starts.",
      d1_t: "Medical & clinical visits",
      d1_d: "Symptoms, allergies, vitals, dosages, consent forms, and clinical procedures.",
      d2_t: "Nursing & pharmacy",
      d2_d: "Administration routes, drug instructions, side effects, and hospital discharge.",
      d3_t: "911 emergency dispatch",
      d3_d: "Rapid emergency triage phrasing, location clarity, breathing checks, and first aid.",
      d4_t: "Courts & legal hearings",
      d4_d: "Oaths, motions, rights advisements, subpoenas, and courtroom procedure.",
      d5_t: "School counseling & IEP",
      d5_d: "Academic evaluations, special education plans, parent-teacher calls, and behavior.",
      d6_t: "Health insurance & claims",
      d6_d: "Deductibles, copays, prior authorizations, benefits coverage, and medical billing.",
      dial_eyebrow: "PAN-HISPANIC + PHARMACEUTICALS",
      dial_title: "Understands regional dialects & fixes drug names",
      dial_sub:
        "Built-in normalization across Mexican, Central American, Caribbean, Andean, Southern Cone, and US Spanglish expressions, plus phonetic Rx repair.",
      dl_eyebrow: "DIRECT GITHUB RELEASES DOWNLOADS",
      dl_title: "Choose your Windows 10 / 11 (64-bit) package",
      dl_sub:
        "Every button downloads the verified binary directly from GitHub Releases — zero middleman servers and no Python installation needed.",
      dl_latest_lbl: "Latest stable release · adandavid98/Interpret-AtEase",
      dl_all_releases: "Browse all Releases on GitHub →",
      dl_rec: "RECOMMENDED · INSTALLER",
      dl1_l1: "Standard Windows installer — no admin privileges required.",
      dl1_l2: "Adds Desktop and Start Menu shortcuts with the official app icon.",
      dl1_l3: "Includes README.txt and clean uninstaller.",
      dl1_btn: "Download Installer (.exe)",
      dl_port: "PORTABLE · NO INSTALL",
      dl2_l1: "Great for USB drives or moving across Windows PCs.",
      dl2_l2: "Extract into a fixed folder (e.g. C:\\Interpret-AtEase).",
      dl2_l3: "Run Interpret-AtEase.exe directly; includes README.txt.",
      dl2_btn: "Download Portable (.zip)",
      dl_mod: "OFFLINE MODELS · AUTO-FETCHED",
      dl3_l1: "No manual step needed: the app fetches this automatically on your first Start click.",
      dl3_l2: "Saved once into %LOCALAPPDATA%\\WhisperLiveKit\\models.",
      dl3_l3: "Use this direct link only to pre-stage models on an offline PC.",
      dl3_btn: "Download Models Pack",
      short_lbl: "Short Vercel download links:",
      qs_eyebrow: "READY IN UNDER 2 MINUTES",
      qs_title: "How to get started",
      s1_t: "Download & install",
      s1_d: "Run Interpret-AtEase-Setup.exe (or unzip the portable archive) and launch the Interpret-AtEase shortcut.",
      s2_t: "Click Start once",
      s2_d: "On first launch in Local Streaming mode it downloads models-pack-v1.zip once; every launch after that is instant and offline.",
      s3_t: "Interpret live calls",
      s3_d: "Choose browser audio or microphone and follow live captions + translations while approving or editing terms in real time.",
      faq_title: "Frequently asked questions",
      q1: "Does it really work 100% free and offline for an 8-hour shift?",
      a1: "Yes. Once the local models are downloaded once, both Zipformer speech streaming and Opus-MT int8 translation run locally on CPU with no usage limits or subscription fees.",
      q2: "Does it re-download models every time I open the app?",
      a2: "No. They are stored once inside %LOCALAPPDATA%\\WhisperLiveKit\\models and loaded directly from disk on every future launch.",
      q3: "How is privacy (HIPAA) handled if I enable optional AI Boost?",
      a3: "Default Local Streaming keeps everything on your PC. If you opt into AI Boost (Groq or Gemini API), audio never leaves your device and phone numbers, dates, emails, and IDs are masked before sending text.",
      q4: "Why might Windows Defender SmartScreen show a prompt on first launch?",
      a4: 'As a free open-source Windows release without a paid commercial code-signing certificate, SmartScreen may ask once. Click "More info" → "Run anyway", or inspect the source and CI build on GitHub.',
      foot_lic: "Open-source Apache-2.0 based on WhisperLiveKit",
      toast_dl: "Starting direct download from GitHub Releases...",
      back_top: "Back to top"
    }
  };

  let currentLang = localStorage.getItem("iae_lang") === "en" ? "en" : "es";
  let isLight = localStorage.getItem("iae_theme") === "light";

  function applyTheme() {
    document.body.classList.toggle("light", isLight);
    const icon = document.getElementById("themeIcon");
    const label = document.getElementById("themeLabel");
    if (icon) icon.textContent = isLight ? "🌙" : "☀️";
    if (label) {
      label.setAttribute("data-i18n", isLight ? "theme_dark" : "theme_light");
      label.textContent = I18N[currentLang][isLight ? "theme_dark" : "theme_light"];
    }
  }

  function applyLang() {
    document.documentElement.lang = currentLang;
    const dict = I18N[currentLang];
    document.querySelectorAll("[data-i18n]").forEach((el) => {
      const key = el.getAttribute("data-i18n");
      if (!key || !(key in dict)) return;
      if (key.endsWith("_html")) {
        el.innerHTML = dict[key];
      } else {
        el.textContent = dict[key];
      }
    });
    const langLabel = document.getElementById("langLabel");
    if (langLabel) langLabel.textContent = currentLang === "es" ? "EN" : "ES";
    const backTopBtn = document.getElementById("backTopBtn");
    if (backTopBtn && dict.back_top) {
      backTopBtn.setAttribute("aria-label", dict.back_top);
      backTopBtn.setAttribute("title", dict.back_top);
    }
    applyTheme();
  }

  function showToast(msg) {
    const toast = document.getElementById("dlToast");
    if (!toast) return;
    toast.textContent = msg;
    toast.classList.add("show");
    clearTimeout(toast._timer);
    toast._timer = setTimeout(() => toast.classList.remove("show"), 3200);
  }

  // Interactive clinical streaming demo
  let demoTimers = [];
  function runDemo() {
    demoTimers.forEach(clearTimeout);
    demoTimers = [];

    const enOrigEl = document.getElementById("demoEnOrig");
    const enTrEl = document.getElementById("demoEnTr");
    const esOrigEl = document.getElementById("demoEsOrig");
    const esTrEl = document.getElementById("demoEsTr");
    if (!enOrigEl || !enTrEl || !esOrigEl || !esTrEl) return;

    const enOrigWords =
      "Hello Ms. Rivera, please take 500 mg of paracetamol every six hours if your fever continues.".split(" ");
    const enTrText =
      "Hola Sra. Rivera, por favor tome 500 mg de paracetamol cada seis horas si continúa la fiebre.";
    const esOrigWords =
      "Doctor, desde anoche traigo mucha calentura y me duele bastante la panza.".split(" ");
    const esTrText =
      "Doctor, since last night I've had a high fever and my stomach hurts quite a bit.";

    const reduceMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (reduceMotion) {
      enOrigEl.textContent = enOrigWords.join(" ");
      enTrEl.textContent = enTrText;
      esOrigEl.textContent = esOrigWords.join(" ");
      esTrEl.textContent = esTrText;
      return;
    }

    enOrigEl.textContent = "";
    enTrEl.textContent = "…";
    esOrigEl.textContent = "";
    esTrEl.textContent = "…";

    enOrigWords.forEach((word, idx) => {
      demoTimers.push(
        setTimeout(() => {
          enOrigEl.textContent = enOrigWords.slice(0, idx + 1).join(" ");
          if (idx === Math.floor(enOrigWords.length / 2)) {
            enTrEl.textContent = "Hola Sra. Rivera, por favor tome 500 mg de paracetamol…";
          }
          if (idx === enOrigWords.length - 1) {
            enTrEl.textContent = enTrText;
          }
        }, 120 * (idx + 1))
      );
    });

    const phase2Delay = 120 * enOrigWords.length + 350;
    esOrigWords.forEach((word, idx) => {
      demoTimers.push(
        setTimeout(() => {
          esOrigEl.textContent = esOrigWords.slice(0, idx + 1).join(" ");
          if (idx === esOrigWords.length - 1) {
            esTrEl.textContent = esTrText;
          }
        }, phase2Delay + 120 * (idx + 1))
      );
    });
  }

  function formatMb(bytes) {
    if (!bytes || typeof bytes !== "number") return null;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  }

  async function hydrateLatestRelease() {
    try {
      const ctrl = new AbortController();
      const timer = setTimeout(() => ctrl.abort(), 5000);
      const resp = await fetch(`https://api.github.com/repos/${OWNER_REPO}/releases/latest`, {
        signal: ctrl.signal,
        headers: { Accept: "application/vnd.github+json" }
      });
      clearTimeout(timer);
      if (!resp.ok) return;
      const rel = await resp.json();
      const tag = rel.tag_name || "v1.1.0";
      const dlTag = document.getElementById("dlVersionTag");
      if (dlTag) dlTag.textContent = tag;

      const assets = Array.isArray(rel.assets) ? rel.assets : [];
      const setupAsset = assets.find((a) => /setup.*\.exe$/i.test(a.name || ""));
      const portableAsset = assets.find((a) => /portable.*\.zip$/i.test(a.name || ""));

      if (setupAsset) {
        const url = setupAsset.browser_download_url || FALLBACK_SETUP;
        document.querySelectorAll('[data-asset="setup"]').forEach((el) => {
          el.setAttribute("href", url);
        });
        const sz = formatMb(setupAsset.size);
        if (sz) {
          document.querySelectorAll(".js-size-setup").forEach((el) => (el.textContent = sz));
        }
      }
      if (portableAsset) {
        const url = portableAsset.browser_download_url || FALLBACK_PORTABLE;
        document.querySelectorAll('[data-asset="portable"]').forEach((el) => {
          el.setAttribute("href", url);
        });
        const sz = formatMb(portableAsset.size);
        if (sz) {
          document.querySelectorAll(".js-size-portable").forEach((el) => (el.textContent = sz));
        }
      }
      document.querySelectorAll('[data-asset="models"]').forEach((el) => {
        if (!el.getAttribute("href")) el.setAttribute("href", FALLBACK_MODELS);
      });
    } catch {
      // Silent fallback to verified static /releases/latest/download/ URLs
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    applyLang();
    runDemo();
    hydrateLatestRelease();

    const langBtn = document.getElementById("langBtn");
    if (langBtn) {
      langBtn.addEventListener("click", () => {
        currentLang = currentLang === "es" ? "en" : "es";
        localStorage.setItem("iae_lang", currentLang);
        applyLang();
      });
    }

    const themeBtn = document.getElementById("themeBtn");
    if (themeBtn) {
      themeBtn.addEventListener("click", () => {
        isLight = !isLight;
        localStorage.setItem("iae_theme", isLight ? "light" : "dark");
        applyTheme();
      });
    }

    const replayBtn = document.getElementById("replayDemoBtn");
    if (replayBtn) {
      replayBtn.addEventListener("click", runDemo);
    }

    document.querySelectorAll(".js-download").forEach((el) => {
      el.addEventListener("click", () => {
        showToast(I18N[currentLang].toast_dl);
      });
    });

    document.querySelectorAll(".faq-q").forEach((btn) => {
      btn.addEventListener("click", () => {
        const item = btn.closest(".faq-item");
        if (!item) return;
        const willOpen = !item.classList.contains("open");
        item.classList.toggle("open", willOpen);
        btn.setAttribute("aria-expanded", willOpen ? "true" : "false");
      });
    });

    const backTopBtn = document.getElementById("backTopBtn");
    if (backTopBtn) {
      const toggleBackTop = () => {
        backTopBtn.classList.toggle("visible", window.scrollY > 400);
      };
      window.addEventListener("scroll", toggleBackTop, { passive: true });
      toggleBackTop();
      backTopBtn.addEventListener("click", () => {
        const reduceMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
        window.scrollTo({ top: 0, behavior: reduceMotion ? "auto" : "smooth" });
      });
    }
  });
})();
