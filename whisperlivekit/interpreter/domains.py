"""Automatic and specialized US interpreting profiles, glossaries, and prompt builders."""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from whisperlivekit.interpreter.medications import apply_medication_glossary

INTERPRETER_DOMAINS: Dict[str, Dict[str, str]] = {
    "auto": {
        "label": "🌐 Automático (Detecta el tema)",
        "description": "Listo al abrir: detecta automáticamente si la llamada es médica, enfermería, 911, legal o escolar.",
        "whisper_prompt": (
            "US English-Spanish call: appointment, symptoms, fever, chest pain, shortness of breath, "
            "prescription, dosage, mg, ml, MRI, CT scan, ultrasound, biopsy, colonoscopy, surgery, "
            "insurance, copay, date of birth, allergies, blood pressure, glucose, insulin, 911 address, "
            "Your Honor, court hearing, bail, IEP counselor. "
            "Cita médica, síntomas, receta, dosis, tomografía, resonancia, seguro, copago, dirección, audiencia."
        ),
        "rules": (
            "Auto-detect the call domain from what is being said (medical consultation, symptoms/procedures, "
            "nursing/home health, pharmacy, 911 emergency, US court/legal, school counseling, or general service) "
            "and automatically apply that domain's exact terminology and register. "
            "Preserve first-person voice, exact medication names, dosages/units (mg, ml, mcg), dates, times, "
            "addresses, legal terms, and negations verbatim without summarizing or omitting details. "
            "Use clear, natural Spanish understood by US Latino callers."
        ),
    },
    "medical": {
        "label": "🏥 Médico / Citas, Síntomas y Procedimientos",
        "description": "Citas médicas, síntomas, estudios (MRI/CT), procedimientos, farmacia y dosis.",
        "whisper_prompt": (
            "Medical interpreting: appointment, DOB, copay, insurance, referral, prescription, dosage, "
            "mg, ml, refill, allergies, symptoms, fever, dizziness, chest pain, shortness of breath, "
            "blood pressure, MRI, CT scan, ultrasound, biopsy, colonoscopy, endoscopy, anesthesia, EKG, lab work, fasting. "
            "Cita médica, síntomas, dosis, resonancia magnética, tomografía, biopsia, alergias, en ayunas."
        ),
        "rules": (
            "Domain: US Medical Interpreting (consultations, symptoms, diagnostic imaging, procedures, pharmacy, insurance). "
            "Preserve first-person voice, exact medication names, numeric dosages/units (mg, ml, mcg), "
            "dates of birth, appointment times, allergies, and negations verbatim. "
            "Use clear, neutral, respectful Spanish understood by US Latino patients."
        ),
    },
    "nursing": {
        "label": "🩺 Enfermería / Visitas",
        "description": "Visitas de enfermería a domicilio, signos vitales, curaciones y alta.",
        "whisper_prompt": (
            "Home health nursing: vital signs, blood pressure, heart rate, oxygen saturation, "
            "blood sugar, glucose, insulin, wound care, dressing change, physical therapy, "
            "mobility, discharge instructions, side effects, caregiver, check-up. "
            "Enfermería, signos vitales, glucosa, insulina, curación, herida, terapia física, alta médica."
        ),
        "rules": (
            "Domain: Nursing & Home Health Visits. "
            "Maintain first-person accuracy for vital sign readings, wound-care steps, insulin/medication schedules, "
            "warning signs, and caregiver instructions. Never round or omit measurements or frequencies."
        ),
    },
    "emergency_911": {
        "label": "🚨 Emergencias 911",
        "description": "Despacho 911: direcciones, estado del paciente y órdenes urgentes.",
        "whisper_prompt": (
            "911 Emergency Dispatch: address, apartment number, cross street, landmark, callback number, "
            "conscious, breathing, chest pain, bleeding, seizure, stroke, overdose, ambulance, paramedics, "
            "police, fire department, CPR, stay on the line. "
            "Emergencia 911, dirección exacta, apartamento, ambulancia, respiración, pecho, sangrado."
        ),
        "rules": (
            "Domain: 911 Emergency Services. "
            "Be ultra-concise, direct, and exact. Preserve street addresses, apartment numbers, cross streets, "
            "phone numbers, ages, and urgent safety/medical commands verbatim without adding filler words."
        ),
    },
    "legal": {
        "label": "⚖️ Tribunales / Legal",
        "description": "Audiencias, jueces, fianza, cargos y terminología jurídica de EE. UU.",
        "whisper_prompt": (
            "US Court & Legal: Your Honor, court, hearing, arraignment, bail, bond, defendant, plaintiff, "
            "public defender, prosecutor, district attorney, plea, guilty, not guilty, no contest, "
            "probation, subpoena, restraining order, sworn testimony, continuance, warrant. "
            "Su Señoría, audiencia, fianza, acusado, fiscal, defensor público, orden de restricción, declaración."
        ),
        "rules": (
            "Domain: US Court & Legal Interpreting. "
            "Use formal legal register. Translate strictly and literally without summarizing, softening, "
            "explaining, or giving legal advice. Preserve exact legal terms, charges, plea phrases, "
            "dates, case numbers, and honorifics ('Your Honor' -> 'Su Señoría')."
        ),
    },
    "school": {
        "label": "🎓 Escuelas / Consejería",
        "description": "Consejería escolar, IEP, Plan 504, calificaciones y asistencia.",
        "whisper_prompt": (
            "US School & Counseling: IEP, Individualized Education Program, 504 plan, guidance counselor, "
            "principal, attendance, tardy, truancy, ESL, ELD, special education, speech therapy, "
            "report card, parent-teacher conference, behavioral plan, suspension, enrollment. "
            "Consejero escolar, programa IEP, educación especial, terapia del habla, asistencia, boleta de calificaciones."
        ),
        "rules": (
            "Domain: US School Counseling & Parent-Teacher Conferences. "
            "Keep a supportive, clear, accurate first-person tone. Preserve US school acronyms (IEP, 504, ESL) "
            "alongside clear Spanish phrasing so parents understand educational plans, schedules, and permissions."
        ),
    },
    "mental_health": {
        "label": "🧠 Salud Mental / Terapia",
        "description": "Terapia, salud conductual, evaluación PHQ-9, ansiedad, pánico y confidencialidad.",
        "whisper_prompt": (
            "US Mental Health & Behavioral Counseling: therapist, counselor, mandated reporter, confidentiality, "
            "suicidal ideation, safety plan, panic attack, flashback, hypervigilance, dissociation, anhedonia, "
            "grounding technique, cognitive distortion, psychotropic medication, trauma, insomnia. "
            "Terapeuta, informante obligatorio, ataque de pánico, pensamientos suicidas, plan de seguridad."
        ),
        "rules": (
            "Domain: Mental Health & Behavioral Health Counseling. "
            "Preserve emotional tone, hesitations, metaphors, and idioms of distress without clinicalizing or "
            "sanitizing the speaker's words. Convey mandated-reporter limits of confidentiality verbatim."
        ),
    },
    "insurance_finance": {
        "label": "📋 Seguros / Finanzas",
        "description": "Reclamos de auto y salud, pólizas, deducibles, copagos y trámites bancarios.",
        "whisper_prompt": (
            "US Insurance & Finance Interpreting: deductible, co-pay, out-of-pocket maximum, in-network, "
            "policyholder, beneficiary, claims adjuster, recorded statement, bodily injury, liability insurance, "
            "collision coverage, total loss, workers compensation, checking account, overdraft, paystub, proof of income. "
            "Deducible, copago, ajustador de reclamos, declaración grabada, titular de la póliza, comprobante de ingresos."
        ),
        "rules": (
            "Domain: US Insurance Claims & Personal Finance. "
            "Use exact US insurance and banking equivalents (deductible=deducible, co-pay=copago, "
            "recorded statement=declaración grabada, quote=cotización, to enroll=inscribirse). "
            "Never confuse quote (cotización) with quota, or enroll with enrolarse."
        ),
    },
    "general": {
        "label": "💬 General",
        "description": "Atención al cliente, trámites cotidianos y conversaciones generales.",
        "whisper_prompt": (
            "Customer service, account number, confirmation, address, phone number, billing, payment, "
            "representative, schedule, callback. Servicio al cliente, número de cuenta, confirmación, dirección."
        ),
        "rules": (
            "Domain: General Bilingual Interpreting. "
            "Translate accurately in first person, preserving names, numbers, dates, and tone."
        ),
    },
}

DEFAULT_DOMAIN = "auto"

# Built-in local post-translation terminology normalizers for common US medical & service terms.
# Each entry: (source_trigger_regex, target_replace_regex, replacement)
_EN_TO_ES_GLOSSARY: List[Tuple[re.Pattern, re.Pattern, str]] = [
    (re.compile(r"\bMRI\b", re.I), re.compile(r"\b(?:MRI|IRM|RMN)\b"), "resonancia magnética (MRI)"),
    (re.compile(r"\b(?:CT|CAT)\s+scan\b", re.I), re.compile(r"\b(?:escaneo|exploraci[oó]n|esc[aá]ner)\s+(?:por\s+)?(?:CT|TC|CAT)\b|\b(?:CT|CAT)\s+scan\b", re.I), "tomografía computarizada"),
    (re.compile(r"\b(?:EKG|ECG)\b"), re.compile(r"\b(?:EKG|ECG)\b"), "electrocardiograma (EKG)"),
    (re.compile(r"\bPCP\b"), re.compile(r"\bPCP\b"), "médico de cabecera (PCP)"),
    (re.compile(r"\bOB/?GYN\b", re.I), re.compile(r"\bOB/?GYN\b", re.I), "ginecólogo/obstetra"),
    (re.compile(r"\bcopay\b", re.I), re.compile(r"\bcopay\b", re.I), "copago"),
    (re.compile(r"\bpap\s+smear\b", re.I), re.compile(r"\b(?:frotis\s+de\s+pap|prueba\s+de\s+pap|pap\s+smear)\b", re.I), "papanicolaou"),
    (re.compile(r"\bover-the-counter\b|\bOTC\b", re.I), re.compile(r"\b(?:sobre\s+el\s+mostrador|por\s+encima\s+del\s+mostrador|OTC)\b", re.I), "sin receta médica"),
    (re.compile(r"\bshortness\s+of\s+breath\b", re.I), re.compile(r"\b(?:corte|corto)\s+de\s+(?:aliento|respiraci[oó]n)\b", re.I), "falta de aire"),
    (re.compile(r"\byour\s+honor\b", re.I), re.compile(r"\b(?:tu|su)\s+honor\b", re.I), "Su Señoría"),
]

_ES_TO_EN_GLOSSARY: List[Tuple[re.Pattern, re.Pattern, str]] = [
    (re.compile(r"\bpapanicolaou\b", re.I), re.compile(r"\bpapanicolaou\b", re.I), "pap smear"),
    (re.compile(r"\bm[eé]dico\s+de\s+cabecera\b", re.I), re.compile(r"\b(?:head\s+doctor|header\s+doctor)\b", re.I), "primary care doctor"),
    (re.compile(r"\bcopago\b", re.I), re.compile(r"\bcopayment\b|\bcopago\b", re.I), "copay"),
    (re.compile(r"\ben\s+ayunas\b", re.I), re.compile(r"\bon\s+an\s+empty\s+stomach\b", re.I), "fasting"),
    (re.compile(r"\bsu\s+se[ñn]or[ií]a\b", re.I), re.compile(r"\byour\s+lordship\b", re.I), "Your Honor"),
    (re.compile(r"\borden\s+de\s+restricci[oó]n\b", re.I), re.compile(r"\brestriction\s+order\b", re.I), "restraining order"),
    (re.compile(r"\baseguranza\b", re.I), re.compile(r"\b(?:aseguranza|assurance)\b", re.I), "health insurance"),
]

# Pre-translation pan-Hispanic / US Latino dialect normalization (ES -> EN MT input only;
# original displayed Spanish captions are never modified).
_ES_REGIONAL_NORMALIZERS: List[Tuple[re.Pattern, str]] = [
    # US Latino / Spanglish everyday & service terms
    (re.compile(r"\b(?:la|su|mi|tu)\s+aseguranza\b", re.I), "el seguro médico"),
    (re.compile(r"\buna\s+aseguranza\b", re.I), "un seguro médico"),
    (re.compile(r"\baseguranza\b", re.I), "seguro médico"),
    (re.compile(r"\blos\s+biles\b", re.I), "las facturas"),
    (re.compile(r"\bbiles\b|\bbilles\b", re.I), "facturas"),
    (re.compile(r"\bun\s+bil\b", re.I), "una factura"),
    (re.compile(r"\bchecar\b|\bchequear\b", re.I), "revisar"),
    (re.compile(r"\bchequ[eé]\b", re.I), "revisé"),
    (re.compile(r"\bcheque[ao]\b", re.I), "reviso"),
    (re.compile(r"\bchecando\b|\bchequeando\b", re.I), "revisando"),
    (re.compile(r"\baplicar\s+para\b", re.I), "solicitar"),
    (re.compile(r"\bapliqu[eé]\s+para\b", re.I), "solicité"),
    (re.compile(r"\bllam(?:ar|o|a)\s+para\s+atr[aá]s\b", re.I), "devolver la llamada"),
    (re.compile(r"\bparquear\b", re.I), "estacionar"),
    (re.compile(r"\btroca\b", re.I), "camioneta"),
    (re.compile(r"\bmarqueta\b", re.I), "supermercado"),
    (re.compile(r"\blonche\b", re.I), "almuerzo"),
    # Pan-Hispanic medical, symptom, body-part, and family regionalisms (MX, CA, Caribbean, Andes, South)
    (re.compile(r"\bgripa\b", re.I), "gripe"),
    (re.compile(r"\bcalentura\b", re.I), "fiebre"),
    (re.compile(r"\bdolor\s+de\s+(?:panza|barriga|guata)\b", re.I), "dolor de estómago"),
    (re.compile(r"\b(?:la|mi|su)\s+(?:panza|barriga|guata)\b", re.I), "el estómago"),
    (re.compile(r"\brabadilla\b", re.I), "espalda baja"),
    (re.compile(r"\banginas\b", re.I), "amígdalas"),
    (re.compile(r"\bbascas\b", re.I), "náuseas"),
    (re.compile(r"\bganas\s+de\s+devolver\b", re.I), "ganas de vomitar"),
    (re.compile(r"\bdevolver\s+el\s+est[oó]mago\b", re.I), "vomitar"),
    (re.compile(r"\bsalpullido\b|\bsarpullido\b", re.I), "erupción en la piel"),
    (re.compile(r"\bronchas\b", re.I), "urticaria"),
    (re.compile(r"\brasqui[ñn]a\b|\bcomez[oó]n\b", re.I), "picazón"),
    (re.compile(r"\bpechuguera\b", re.I), "congestión en el pecho"),
    (re.compile(r"\btengo\s+fatiga\s+(?:para\s+respirar|en\s+el\s+pecho)\b", re.I), "tengo falta de aire"),
    (re.compile(r"\bchuchos?\s+de\s+fr[ií]o\b", re.I), "escalofríos"),
    (re.compile(r"\b(?:un\s+)?(?:soponcio|patat[uú]s|vah[ií]do)\b", re.I), "un desmayo"),
    (re.compile(r"\bse\s+me\s+zaf[oó]\b", re.I), "se me dislocó"),
    (re.compile(r"\bzafadura\b", re.I), "dislocación"),
    (re.compile(r"\bfalseadura\b", re.I), "esguince"),
    (re.compile(r"\bchich[oó]n\b|\bchipote\b", re.I), "bulto inflamado"),
    (re.compile(r"\bmoretones\b", re.I), "hematomas"),
    (re.compile(r"\bmoret[oó]n\b", re.I), "hematoma"),
    (re.compile(r"\bhinc[oó]n\b|\bcorrientazo\b", re.I), "dolor punzante"),
    (re.compile(r"\bentumid([oa]s?)\b", re.I), r"entumecid\1"),
    (re.compile(r"\br[eé]cipe\b", re.I), "receta médica"),
    (re.compile(r"\bpiquete\s+de\b", re.I), "picadura de"),
    (re.compile(r"\b(?:la|mi|su)\s+(?:mamila|pacha|tetero)\b", re.I), "el biberón"),
    (re.compile(r"\b(?:mamila|pacha|tetero)\b", re.I), "biberón"),
    (re.compile(r"\bhacer\s+del\s+ba[ñn]o\b|\bobrar\b|\bir\s+del\s+cuerpo\b", re.I), "evacuar"),
    (re.compile(r"\bsoltura\s+(?:de|en\s+el)\s+est[oó]mago\b", re.I), "diarrea"),
    (re.compile(r"\bandar\s+suelto(?:\s+del\s+est[oó]mago)?\b", re.I), "tener diarrea"),
    (re.compile(r"\bme\s+alivi[eé]\s+de\s+(mi|un[oa]?)\s+(beb[eé]|ni[ñn][oa]|hij[oa])\b", re.I), r"di a luz a \1 \2"),
    (re.compile(r"\b(tengo|tienes|tiene|tenemos|tienen|tener|traigo|trae)\s+(?:la\s+)?(?:cruda|goma|guayabo|chuchaqui)\b", re.I), r"\1 resaca"),
    (re.compile(r"\b(?:estoy|est[aá]s|est[aá]|ando|andas|anda)\s+crud[oa]\b", re.I), "tengo resaca"),
    (re.compile(r"\b(?:chamacos|patojos|cipotes|escuincles|gurises)\b", re.I), "niños"),
    (re.compile(r"\b(?:chamaca|patoja)\b", re.I), "niña"),
    (re.compile(r"\b(?:chamaco|patojo|cipote|escuincle|gur[ií])\b", re.I), "niño"),
    (re.compile(r"\bcitatorio\b", re.I), "citación judicial"),
]


def normalize_spanish_regionalisms(text: str) -> str:
    """Rewrite regional LatAm Spanish & US Spanglish into neutral Spanish before ES->EN MT."""
    out = text or ""
    if not out.strip():
        return out
    for pat, repl in _ES_REGIONAL_NORMALIZERS:
        out = pat.sub(repl, out)
    return out


def get_domain(domain_id: str) -> Dict[str, str]:
    """Return a domain profile dict, falling back to 'auto' if unknown."""
    key = (domain_id or DEFAULT_DOMAIN).strip().lower()
    return INTERPRETER_DOMAINS.get(key, INTERPRETER_DOMAINS[DEFAULT_DOMAIN])


def list_domains() -> List[Dict[str, str]]:
    """Return domain metadata ordered for API and UI dropdowns."""
    return [
        {
            "id": key,
            "label": info["label"],
            "description": info["description"],
        }
        for key, info in INTERPRETER_DOMAINS.items()
    ]


def build_stt_prompt(
    domain_id: str,
    custom_glossary: str = "",
    recent_context: str = "",
    learned_terms: Optional[List[str]] = None,
) -> str:
    """Build a Whisper initial_prompt combining domain terms, learned vocabulary, custom glossary, and recent context."""
    parts = [get_domain(domain_id)["whisper_prompt"].strip()]
    if learned_terms:
        parts.append(", ".join(learned_terms[:16]))
    extra = (custom_glossary or "").strip()
    if extra:
        parts.append(extra)
    recent = (recent_context or "").strip()
    if recent:
        # Keep only the latest ~180 chars of recent turns so prompt stays well under Whisper's 224-token cap
        parts.append(recent[-180:].strip())
    combined = " ".join(p for p in parts if p)
    return combined[:600].strip()


def apply_local_glossary(
    source_text: str,
    translated_text: str,
    src_lang: str,
    tgt_lang: str,
) -> str:
    """Refine common US medical/service/legal terms in local CTranslate2 output."""
    if not translated_text or not source_text or src_lang == tgt_lang:
        return translated_text
    rules = _EN_TO_ES_GLOSSARY if (src_lang == "en" and tgt_lang == "es") else (
        _ES_TO_EN_GLOSSARY if (src_lang == "es" and tgt_lang == "en") else ()
    )
    out = translated_text
    for src_pat, tgt_pat, repl in rules:
        if src_pat.search(source_text):
            out = tgt_pat.sub(repl, out)
    return apply_medication_glossary(source_text, out, src_lang, tgt_lang)


_MEDICATION_GUIDANCE = (
    "Preserve exact medication, brand, and vaccine names alongside dosages verbatim, repair obvious ASR phonetic typos "
    "on drug names (e.g. paracetal->paracetamol, ibuprofin->ibuprofen), and include clear US/LatAm equivalents when needed "
    "(e.g. paracetamol <-> acetaminofén (paracetamol), salbutamol <-> albuterol (salbutamol)). "
)


_DIALECT_GUIDANCE = (
    "Understand all regional Hispanic/Latin American Spanish varieties, idioms, colloquialisms, and US Spanglish "
    "(Mexico, Central America, Caribbean, Andes, Southern Cone, e.g. gripa=flu, calentura=fever, panza/guata=stomach, "
    "anginas=tonsils, bascas/devolver=nausea/vomiting, ronchas/salpullido=hives/rash, aseguranza=insurance, biles=bills, "
    "checar=check, récipe=prescription) and disambiguate context-dependent words accurately into natural English "
    "(e.g. guagua=bus in Caribbean vs baby in Andes; me alivié de un bebé/niña=I gave birth to [never 'relieved myself']; "
    "constipado=nasal congestion in LatAm vs constipated; fatiga=shortness of breath in Caribbean vs fatigue). "
)


def build_gemini_instruction(
    domain_id: str,
    translate: bool,
    custom_glossary: str = "",
    recent_context: str = "",
    memory_examples: Optional[List[Tuple[str, str]]] = None,
    learned_terms: Optional[List[str]] = None,
) -> str:
    """Build specialized first-person interpreter prompt for Gemini direct audio processing."""
    profile = get_domain(domain_id)
    rules = profile["rules"]
    glossary_line = f"\nUser glossary / names / terms: {custom_glossary.strip()}" if (custom_glossary or "").strip() else ""
    learned_line = f"\nPreferred recurring vocabulary: {', '.join(learned_terms[:15])}" if learned_terms else ""
    examples_line = ""
    if memory_examples and translate:
        formatted = " | ".join(f'"{s}" -> "{t}"' for s, t in memory_examples[:4])
        examples_line = f"\nApproved reference translations from past calls: {formatted}"
    context_line = f"\nRecent conversation context: {recent_context.strip()[-250:]}" if (recent_context or "").strip() else ""

    if translate:
        return (
            "You are a certified professional US English-Spanish interpreter.\n"
            f"{rules}\n"
            "Core interpreting rules: translate faithfully in first person, never add personal opinions, "
            "never omit short greetings, affirmations, closings, numbers, doses, dates, addresses, or negations.\n"
            f"{_DIALECT_GUIDANCE}\n"
            f"{_MEDICATION_GUIDANCE}\n"
            "Listen to the audio clip and output JSON:\n"
            "1) If there is no intelligible speech (silence or pure noise), set has_speech=false and empty strings.\n"
            "2) Transcribe verbatim what was spoken in `original` (never translate `original`).\n"
            "3) Set `detected_lang` to 'en' if spoken in English or 'es' if spoken in Spanish.\n"
            "4) Set `translation` to the accurate natural translation into the OTHER language "
            "(if 'en' -> Spanish; if 'es' -> English)."
            f"{glossary_line}{learned_line}{examples_line}{context_line}"
        )

    return (
        "You are a verbatim bilingual English-Spanish speech transcriber.\n"
        f"{rules}\n"
        "Listen to the audio clip and output JSON:\n"
        "1) If there is no intelligible speech, set has_speech=false and empty strings.\n"
        "2) Transcribe verbatim in `original`, set `detected_lang` to 'en' or 'es', and set `translation` to ''."
        f"{glossary_line}{learned_line}{context_line}"
    )


_NEUTRAL_ES_GUIDANCE = (
    "Use clear, neutral Spanish understood across all Latin American countries without forcing awkward Spain-only phrasing. "
    "Prefer consistent formal usted in adult medical/legal consultations unless addressing a child, and resolve "
    'context-dependent expressions accurately (e.g. food vs medical context: "what did you have?" about a meal -> '
    '"¿qué comió?", "dressing on the side" about salad -> "aderezo aparte"). '
)


def build_api_translate_system_prompt(
    domain_id: str,
    src_name: str,
    tgt_name: str,
    custom_glossary: str = "",
    memory_examples: Optional[List[Tuple[str, str]]] = None,
    learned_terms: Optional[List[str]] = None,
) -> str:
    """Build specialized system prompt for OpenAI-compatible chat translation."""
    profile = get_domain(domain_id)
    glossary_line = f" Domain glossary: {custom_glossary.strip()}." if (custom_glossary or "").strip() else ""
    learned_line = f" Preferred vocabulary: {', '.join(learned_terms[:12])}." if learned_terms else ""
    examples_line = ""
    if memory_examples:
        formatted = " | ".join(f'"{s}" -> "{t}"' for s, t in memory_examples[:4])
        examples_line = f" Reference translations: {formatted}."
    return (
        f"You are a certified professional US {src_name}-{tgt_name} interpreter. "
        f"{profile['rules']} "
        f"Preserve first-person voice, numbers, doses, dates, addresses, and negations verbatim. "
        f"{_MEDICATION_GUIDANCE}"
        f"{_DIALECT_GUIDANCE if src_name == 'Spanish' else _NEUTRAL_ES_GUIDANCE}"
        f"Translate EVERY sentence, including short greetings, affirmations, and closings (such as Okay, Right, Yes, No, Thank you, Goodbye) completely without omitting trailing words. "
        f"Translate the user's utterance faithfully from {src_name} to {tgt_name}.{glossary_line}{learned_line}{examples_line} "
        f"Output ONLY the translation with no quotes or commentary."
    )
