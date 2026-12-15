"""Bilingual EN <-> ES medication catalog, ASR phonetic repair, and local MT glossary."""

from __future__ import annotations

import difflib
import re
from typing import Dict, List, Optional, Tuple

# Curated catalog of high-frequency medications prescribed across primary care, pediatrics,
# ER, OB/GYN, cardiology, endocrinology, mental health, dermatology, and outpatient pharmacy.
# Tuple format: (en_name, es_name, domain)
_MEDICATION_PAIRS: Tuple[Tuple[str, str, str], ...] = (
    # --- Pain, Fever, Anti-inflammatory & Migraine ---
    ("paracetamol", "paracetamol", "medical"),
    ("acetaminophen", "acetaminofén (paracetamol)", "medical"),
    ("ibuprofen", "ibuprofeno", "medical"),
    ("naproxen", "naproxeno", "medical"),
    ("aspirin", "aspirina", "medical"),
    ("diclofenac", "diclofenaco", "medical"),
    ("meloxicam", "meloxicam", "medical"),
    ("celecoxib", "celecoxib", "medical"),
    ("ketorolac", "ketorolaco", "medical"),
    ("indomethacin", "indometacina", "medical"),
    ("tramadol", "tramadol", "medical"),
    ("oxycodone", "oxicodona", "medical"),
    ("hydrocodone", "hidrocodona", "medical"),
    ("morphine", "morfina", "medical"),
    ("codeine", "codeína", "medical"),
    ("fentanyl", "fentanilo", "emergency_911"),
    ("cyclobenzaprine", "ciclobenzaprina", "medical"),
    ("methocarbamol", "metocarbamol", "medical"),
    ("tizanidine", "tizanidina", "medical"),
    ("baclofen", "baclofeno", "medical"),
    ("sumatriptan", "sumatriptán", "medical"),
    ("rizatriptan", "rizatriptán", "medical"),
    ("lidocaine", "lidocaína", "medical"),
    # --- Antibiotics, Antivirals & Antifungals ---
    ("amoxicillin", "amoxicilina", "medical"),
    ("amoxicillin-clavulanate", "amoxicilina con ácido clavulánico", "medical"),
    ("penicillin", "penicilina", "medical"),
    ("azithromycin", "azitromicina", "medical"),
    ("clarithromycin", "claritromicina", "medical"),
    ("erythromycin", "eritromicina", "medical"),
    ("cephalexin", "cefalexina", "medical"),
    ("ceftriaxone", "ceftriaxona", "medical"),
    ("cefdinir", "cefdinir", "medical"),
    ("cefuroxime", "cefuroxima", "medical"),
    ("doxycycline", "doxiciclina", "medical"),
    ("minocycline", "minociclina", "medical"),
    ("clindamycin", "clindamicina", "medical"),
    ("ciprofloxacin", "ciprofloxacino", "medical"),
    ("levofloxacin", "levofloxacino", "medical"),
    ("moxifloxacin", "moxifloxacino", "medical"),
    ("metronidazole", "metronidazol", "medical"),
    ("trimethoprim", "trimetoprima", "medical"),
    ("sulfamethoxazole", "sulfametoxazol", "medical"),
    ("nitrofurantoin", "nitrofurantoína", "medical"),
    ("vancomycin", "vancomicina", "medical"),
    ("oseltamivir", "oseltamivir", "medical"),
    ("acyclovir", "aciclovir", "medical"),
    ("valacyclovir", "valaciclovir", "medical"),
    ("fluconazole", "fluconazol", "medical"),
    ("nystatin", "nistatina", "medical"),
    ("clotrimazole", "clotrimazol", "medical"),
    ("ketoconazole", "ketoconazol", "medical"),
    ("terbinafine", "terbinafina", "medical"),
    ("mupirocin", "mupirocina", "medical"),
    ("permethrin", "permetrina", "medical"),
    # --- Respiratory, Asthma, Allergies & Corticosteroids ---
    ("albuterol", "albuterol (salbutamol)", "medical"),
    ("ipratropium", "ipratropio", "medical"),
    ("fluticasone", "fluticasona", "medical"),
    ("budesonide", "budesonida", "medical"),
    ("beclomethasone", "beclometasona", "medical"),
    ("montelukast", "montelukast", "medical"),
    ("cetirizine", "cetirizina", "medical"),
    ("loratadine", "loratadina", "medical"),
    ("fexofenadine", "fexofenadina", "medical"),
    ("diphenhydramine", "difenhidramina", "medical"),
    ("hydroxyzine", "hidroxicina", "medical"),
    ("chlorpheniramine", "clorfeniramina", "medical"),
    ("pseudoephedrine", "pseudoefedrina", "medical"),
    ("phenylephrine", "fenilefrina", "medical"),
    ("oxymetazoline", "oximetazolina", "medical"),
    ("guaifenesin", "guaifenesina", "medical"),
    ("dextromethorphan", "dextrometorfano", "medical"),
    ("benzonatate", "benzonatato", "medical"),
    ("prednisone", "prednisona", "medical"),
    ("prednisolone", "prednisolona", "medical"),
    ("methylprednisolone", "metilprednisolona", "medical"),
    ("dexamethasone", "dexametasona", "medical"),
    ("epinephrine", "epinefrina", "emergency_911"),
    # --- GI, Reflux, Nausea & Bowel ---
    ("omeprazole", "omeprazol", "medical"),
    ("pantoprazole", "pantoprazol", "medical"),
    ("esomeprazole", "esomeprazol", "medical"),
    ("lansoprazole", "lansoprazol", "medical"),
    ("famotidine", "famotidina", "medical"),
    ("ondansetron", "ondansetrón", "medical"),
    ("metoclopramide", "metoclopramida", "medical"),
    ("promethazine", "prometazina", "medical"),
    ("meclizine", "meclizina", "medical"),
    ("loperamide", "loperamida", "medical"),
    ("bismuth subsalicylate", "subsalicilato de bismuto", "medical"),
    ("polyethylene glycol", "polietilenglicol", "medical"),
    ("docusate", "docusato", "medical"),
    ("lactulose", "lactulosa", "medical"),
    ("sucralfate", "sucralfato", "medical"),
    ("simethicone", "simeticona", "medical"),
    ("dicyclomine", "diciclomina", "medical"),
    # --- Cardiovascular, Blood Pressure, Cholesterol & Blood Thinners ---
    ("lisinopril", "lisinopril", "medical"),
    ("enalapril", "enalapril", "medical"),
    ("losartan", "losartán", "medical"),
    ("valsartan", "valsartán", "medical"),
    ("irbesartan", "irbesartán", "medical"),
    ("olmesartan", "olmesartán", "medical"),
    ("amlodipine", "amlodipino", "medical"),
    ("nifedipine", "nifedipino", "medical"),
    ("metoprolol", "metoprolol", "medical"),
    ("carvedilol", "carvedilol", "medical"),
    ("propranolol", "propranolol", "medical"),
    ("atenolol", "atenolol", "medical"),
    ("clonidine", "clonidina", "medical"),
    ("hydralazine", "hidralazina", "medical"),
    ("furosemide", "furosemida", "medical"),
    ("hydrochlorothiazide", "hidroclorotiazida", "medical"),
    ("spironolactone", "espironolactona", "medical"),
    ("diltiazem", "diltiazem", "medical"),
    ("verapamil", "verapamilo", "medical"),
    ("digoxin", "digoxina", "medical"),
    ("amiodarone", "amiodarona", "medical"),
    ("nitroglycerin", "nitroglicerina", "emergency_911"),
    ("atorvastatin", "atorvastatina", "medical"),
    ("rosuvastatin", "rosuvastatina", "medical"),
    ("simvastatin", "simvastatina", "medical"),
    ("pravastatin", "pravastatina", "medical"),
    ("ezetimibe", "ezetimiba", "medical"),
    ("fenofibrate", "fenofibrato", "medical"),
    ("warfarin", "warfarina", "medical"),
    ("apixaban", "apixabán", "medical"),
    ("rivaroxaban", "rivaroxabán", "medical"),
    ("dabigatran", "dabigatrán", "medical"),
    ("clopidogrel", "clopidogrel", "medical"),
    ("enoxaparin", "enoxaparina", "medical"),
    ("heparin", "heparina", "medical"),
    # --- Diabetes & Thyroid ---
    ("metformin", "metformina", "medical"),
    ("glipizide", "glipizida", "medical"),
    ("glimepiride", "glimepirida", "medical"),
    ("glyburide", "gliburida", "medical"),
    ("insulin", "insulina", "nursing"),
    ("insulin glargine", "insulina glargina", "nursing"),
    ("insulin lispro", "insulina lispro", "nursing"),
    ("insulin aspart", "insulina asparta", "nursing"),
    ("semaglutide", "semaglutida", "medical"),
    ("liraglutide", "liraglutida", "medical"),
    ("dulaglutide", "dulaglutida", "medical"),
    ("tirzepatide", "tirzepatida", "medical"),
    ("empagliflozin", "empagliflozina", "medical"),
    ("dapagliflozin", "dapagliflozina", "medical"),
    ("sitagliptin", "sitagliptina", "medical"),
    ("levothyroxine", "levotiroxina", "medical"),
    ("methimazole", "metimazol", "medical"),
    # --- Mental Health, Neurology & Sleep ---
    ("sertraline", "sertralina", "mental_health"),
    ("fluoxetine", "fluoxetina", "mental_health"),
    ("escitalopram", "escitalopram", "mental_health"),
    ("citalopram", "citalopram", "mental_health"),
    ("paroxetine", "paroxetina", "mental_health"),
    ("venlafaxine", "venlafaxina", "mental_health"),
    ("duloxetine", "duloxetina", "mental_health"),
    ("bupropion", "bupropión", "mental_health"),
    ("mirtazapine", "mirtazapina", "mental_health"),
    ("trazodone", "trazodona", "mental_health"),
    ("buspirone", "buspirona", "mental_health"),
    ("alprazolam", "alprazolam", "mental_health"),
    ("lorazepam", "lorazepam", "mental_health"),
    ("clonazepam", "clonazepam", "mental_health"),
    ("diazepam", "diazepam", "mental_health"),
    ("zolpidem", "zolpidem", "mental_health"),
    ("quetiapine", "quetiapina", "mental_health"),
    ("risperidone", "risperidona", "mental_health"),
    ("aripiprazole", "aripiprazol", "mental_health"),
    ("olanzapine", "olanzapina", "mental_health"),
    ("haloperidol", "haloperidol", "mental_health"),
    ("lithium", "litio", "mental_health"),
    ("gabapentin", "gabapentina", "medical"),
    ("pregabalin", "pregabalina", "medical"),
    ("levetiracetam", "levetiracetam", "medical"),
    ("carbamazepine", "carbamazepina", "medical"),
    ("lamotrigine", "lamotrigina", "medical"),
    ("topiramate", "topiramato", "medical"),
    ("donepezil", "donepezilo", "medical"),
    ("memantine", "memantina", "medical"),
    ("methylphenidate", "metilfenidato", "school"),
    # --- Gout, Autoimmune, Urology, OB/GYN, Skin, Eye & Emergency Antidotes ---
    ("allopurinol", "alopurinol", "medical"),
    ("colchicine", "colchicina", "medical"),
    ("methotrexate", "metotrexato", "medical"),
    ("hydroxychloroquine", "hidroxicloroquina", "medical"),
    ("alendronate", "alendronato", "medical"),
    ("tamsulosin", "tamsulosina", "medical"),
    ("finasteride", "finasterida", "medical"),
    ("oxybutynin", "oxibutinina", "medical"),
    ("sildenafil", "sildenafilo", "medical"),
    ("oxytocin", "oxitocina", "medical"),
    ("misoprostol", "misoprostol", "medical"),
    ("progesterone", "progesterona", "medical"),
    ("estradiol", "estradiol", "medical"),
    ("folic acid", "ácido fólico", "medical"),
    ("ferrous sulfate", "sulfato ferroso", "medical"),
    ("potassium chloride", "cloruro de potasio", "medical"),
    ("magnesium sulfate", "sulfato de magnesio", "medical"),
    ("calcium carbonate", "carbonato de calcio", "medical"),
    ("hydrocortisone", "hidrocortisona", "medical"),
    ("triamcinolone", "triamcinolona", "medical"),
    ("clobetasol", "clobetasol", "medical"),
    ("latanoprost", "latanoprost", "medical"),
    ("timolol", "timolol", "medical"),
    ("naloxone", "naloxona", "emergency_911"),
)

# High-frequency US/LatAm commercial brand names recognized in ASR & preserved verbatim.
_BRAND_NAMES: Tuple[str, ...] = (
    "Tylenol", "Advil", "Motrin", "Aleve", "Benadryl", "Zyrtec", "Claritin", "Allegra",
    "Mucinex", "Pepcid", "Nexium", "Prilosec", "Zofran", "Imodium", "Pepto-Bismol",
    "MiraLAX", "Singulair", "Flonase", "Lipitor", "Crestor", "Eliquis", "Xarelto",
    "Plavix", "Coumadin", "Lasix", "Lantus", "Humalog", "Ozempic", "Wegovy",
    "Jardiance", "Januvia", "Synthroid", "Zoloft", "Prozac", "Lexapro", "Cymbalta",
    "Wellbutrin", "Xanax", "Ativan", "Ambien", "Keppra", "Lyrica", "EpiPen",
    "Narcan", "Tamiflu", "Paxlovid", "Augmentin", "Zithromax", "Flagyl", "Bactrim",
    "Flomax", "Adderall", "Ritalin",
)

# Direct ASR phonetic distortion repairs: misheard token -> (canonical EN, canonical ES)
_DIRECT_STT_MED_FIXES: Dict[str, Tuple[str, str]] = {
    "paracetal": ("paracetamol", "paracetamol"),
    "paracetemol": ("paracetamol", "paracetamol"),
    "paracetmol": ("paracetamol", "paracetamol"),
    "parasetamol": ("paracetamol", "paracetamol"),
    "paracitamol": ("paracetamol", "paracetamol"),
    "parasitamol": ("paracetamol", "paracetamol"),
    "acetaminofen": ("acetaminophen", "acetaminofén"),
    "acetominophen": ("acetaminophen", "acetaminofén"),
    "acetaminophene": ("acetaminophen", "acetaminofén"),
    "acetaminofeno": ("acetaminophen", "acetaminofén"),
    "ibuprofin": ("ibuprofen", "ibuprofeno"),
    "ibuprophin": ("ibuprofen", "ibuprofeno"),
    "ibuprophen": ("ibuprofen", "ibuprofeno"),
    "iboprofen": ("ibuprofen", "ibuprofeno"),
    "ibuprofeno": ("ibuprofen", "ibuprofeno"),
    "amoxacillin": ("amoxicillin", "amoxicilina"),
    "amoxicilin": ("amoxicillin", "amoxicilina"),
    "amoxisilina": ("amoxicillin", "amoxicilina"),
    "azithromicin": ("azithromycin", "azitromicina"),
    "azitromicin": ("azithromycin", "azitromicina"),
    "azitromisina": ("azithromycin", "azitromicina"),
    "omeprazol": ("omeprazole", "omeprazol"),
    "omeprasol": ("omeprazole", "omeprazol"),
    "pantoprazol": ("pantoprazole", "pantoprazol"),
    "esomeprazol": ("esomeprazole", "esomeprazol"),
    "metphormin": ("metformin", "metformina"),
    "metformina": ("metformin", "metformina"),
    "albuteral": ("albuterol", "albuterol"),
    "prednizone": ("prednisone", "prednisona"),
    "gabapentine": ("gabapentin", "gabapentina"),
    "loratadin": ("loratadine", "loratadina"),
    "cetirizin": ("cetirizine", "cetirizina"),
    "tylenol": ("Tylenol", "Tylenol"),
    "tilenol": ("Tylenol", "Tylenol"),
    "benadril": ("Benadryl", "Benadryl"),
    "ibupropen": ("ibuprofen", "ibuprofeno"),
    "naproxeno": ("naproxen", "naproxeno"),
}

_MED_CONTEXT_RE = re.compile(
    r"\b(?:mg|mcg|ml|pill|pills|tablet|tablets|capsule|capsules|dose|dosage|take|took|taking|"
    r"prescrib\w*|prescription|medication|medicine|refill|pharmacy|tomar|tome|tomé|tomando|"
    r"pastilla|pastillas|tableta|tabletas|receta|recet[oó]|medicamento|medicina|jarabe|gotas|"
    r"dosis|farmacia|al[eé]rgic\w*|allergic)\b",
    re.I,
)

# Common English/Spanish conversational suffixes that should never trigger fuzzy drug matching.
_NON_MED_WORDS = frozenset({
    "parachut", "paralyze", "parallel", "paramedic", "paramedics", "paragraph",
    "different", "actually", "recently", "probably", "hospital", "yesterday",
    "medicine", "medical", "symptoms", "pregnant", "children", "daughter",
    "antibiotic", "antibiotics", "pharmacy", "insurance", "appointment",
    "problema", "estomago", "garganta", "medicamento", "medicamentos", "farmacia",
    "hospital", "consulta", "alergico", "alergica", "diarrea", "vomitar",
    "respirar", "presion", "enfermedad", "infeccion", "recetar", "recetaron",
})


def _strip_accents(s: str) -> str:
    return (
        s.lower()
        .replace("á", "a")
        .replace("é", "e")
        .replace("í", "i")
        .replace("ó", "o")
        .replace("ú", "u")
        .replace("ü", "u")
        .replace("ñ", "n")
    )


def _phonetic_key(word: str) -> str:
    w = _strip_accents(re.sub(r"[^a-záéíóúüñ]", "", word.lower()))
    w = re.sub(r"c(?=[ei])", "s", w)
    w = w.replace("ph", "f").replace("qu", "k").replace("z", "s")
    w = re.sub(r"(.)\1+", r"\1", w)
    return w


def _build_lookup_tables():
    en_by_key: Dict[str, str] = {}
    es_by_key: Dict[str, str] = {}
    en_canon: Dict[str, str] = {}
    es_canon: Dict[str, str] = {}

    def _register(word: str, target_en: str, target_es: str) -> None:
        clean_en = target_en.strip()
        clean_es = target_es.strip()
        base_en = clean_en.split(" (", 1)[0].strip()
        base_es = clean_es.split(" (", 1)[0].strip()
        if " " not in word and len(word) >= 6:
            k = _phonetic_key(word)
            en_by_key.setdefault(k, base_en)
            en_canon.setdefault(_strip_accents(word), base_en)
            es_by_key.setdefault(k, base_es)
            es_canon.setdefault(_strip_accents(word), base_es)

    for en_n, es_n, _ in _MEDICATION_PAIRS:
        base_es = es_n.split(" (", 1)[0].strip()
        _register(en_n, en_n, base_es)
        _register(base_es, en_n, base_es)
    for b in _BRAND_NAMES:
        if " " not in b and "-" not in b:
            k = _phonetic_key(b)
            en_by_key.setdefault(k, b)
            es_by_key.setdefault(k, b)
            en_canon.setdefault(_strip_accents(b), b)
            es_canon.setdefault(_strip_accents(b), b)

    return en_by_key, es_by_key, en_canon, es_canon


_EN_PHON_MAP, _ES_PHON_MAP, _EN_CANON, _ES_CANON = _build_lookup_tables()
_PHON_KEYS = sorted(_EN_PHON_MAP.keys())
_TOKEN_RE = re.compile(r"\b([A-Za-zÁÉÍÓÚÜÑáéíóúüñ]{6,})\b")


def repair_medication_stt(text: str, lang: str, is_final: bool = True) -> str:
    """Repair phonetic ASR errors on medication names in EN/ES subtitles with minimal CPU cost."""
    if not text or not text.strip():
        return text
    is_es = lang == "es"
    has_med_ctx = bool(_MED_CONTEXT_RE.search(text))
    n_len = len(text)
    trailing_incomplete = (not is_final) and bool(text) and text[-1].isalpha()

    def _repl(m: re.Match[str]) -> str:
        raw = m.group(1)
        if trailing_incomplete and m.end() == n_len:
            return raw
        low = _strip_accents(raw)
        if low in _NON_MED_WORDS:
            return raw

        # Keep valid Spanish/English canonical spellings intact for that language
        if not is_es and low in _EN_CANON and _EN_CANON[low].lower() == raw.lower():
            return _EN_CANON[low]
        if is_es and low in _ES_CANON and _strip_accents(_ES_CANON[low]) == low:
            return _ES_CANON[low]

        direct = _DIRECT_STT_MED_FIXES.get(low)
        if direct is not None:
            cand = direct[1] if is_es else direct[0]
            if cand == "omeprazol" and not is_es:
                cand = "omeprazole"
            return cand

        if len(low) < 7 or low.endswith(("tion", "cion", "sions", "mente", "ingly")):
            return raw

        pkey = _phonetic_key(raw)
        if len(pkey) < 5:
            return raw
        cutoff = 0.82 if has_med_ctx else 0.87
        matches = difflib.get_close_matches(pkey, _PHON_KEYS, n=1, cutoff=cutoff)
        if not matches:
            return raw
        best_key = matches[0]
        if best_key[:2] != pkey[:2]:
            return raw
        return (_ES_PHON_MAP if is_es else _EN_PHON_MAP)[best_key]

    return _TOKEN_RE.sub(_repl, text)


def _build_mt_glossary() -> Tuple[
    List[Tuple[re.Pattern, re.Pattern, str]],
    List[Tuple[re.Pattern, re.Pattern, str]],
]:
    en_to_es: List[Tuple[re.Pattern, re.Pattern, str]] = []
    es_to_en: List[Tuple[re.Pattern, re.Pattern, str]] = []

    for en_n, es_n, _ in _MEDICATION_PAIRS:
        if en_n != es_n:
            src_en = re.compile(rf"\b{re.escape(en_n)}\b", re.I)
            # Replace untranslated English form inside Spanish output unless Spanish form is already there
            tgt_en_leak = re.compile(rf"\b{re.escape(en_n)}\b", re.I)
            en_to_es.append((src_en, tgt_en_leak, es_n))

        es_base = es_n.split(" (", 1)[0].strip()
        if es_base != en_n or en_n in ("paracetamol", "salbutamol"):
            src_es = re.compile(rf"\b{re.escape(es_base)}\b", re.I)
            en_target = "acetaminophen (paracetamol)" if es_base == "paracetamol" else (
                "albuterol (salbutamol)" if es_base == "salbutamol" else en_n
            )
            tgt_es_leak = re.compile(rf"\b{re.escape(es_base)}\b", re.I)
            es_to_en.append((src_es, tgt_es_leak, en_target))

    # Special case: salbutamol spoken in Spanish -> US English albuterol (salbutamol)
    es_to_en.append((
        re.compile(r"\bsalbutamol\b", re.I),
        re.compile(r"\bsalbutamol\b", re.I),
        "albuterol (salbutamol)",
    ))
    return en_to_es, es_to_en


_EN_TO_ES_MEDS, _ES_TO_EN_MEDS = _build_mt_glossary()


def apply_medication_glossary(
    source_text: str,
    translated_text: str,
    src_lang: str,
    tgt_lang: str,
) -> str:
    """Fix untranslated or US/LatAm-mismatched medication names in local MT output."""
    if not translated_text or not source_text or src_lang == tgt_lang:
        return translated_text
    rules = _EN_TO_ES_MEDS if (src_lang == "en" and tgt_lang == "es") else (
        _ES_TO_EN_MEDS if (src_lang == "es" and tgt_lang == "en") else ()
    )
    out = translated_text
    for src_pat, tgt_pat, repl in rules:
        if src_pat.search(source_text):
            # Avoid double parenthetical like "acetaminofén (paracetamol) (paracetamol)"
            base = repl.split(" (", 1)[0].strip().lower()
            if base in out.lower() and repl.lower() in out.lower():
                continue
            out = tgt_pat.sub(repl, out)
    return out


def get_medication_terms_for_seed() -> List[Tuple[str, str, str, str, str]]:
    """Export bidirectional EN <-> ES medication glossary rows for InterpreterMemory seeding."""
    rows: List[Tuple[str, str, str, str, str]] = []
    for en_n, es_n, dom in _MEDICATION_PAIRS:
        rows.append(("en", "es", en_n, es_n, dom))
        es_base = es_n.split(" (", 1)[0].strip()
        if es_base == "paracetamol":
            rows.append(("es", "en", "paracetamol", "acetaminophen (paracetamol)", dom))
        elif es_base != en_n:
            rows.append(("es", "en", es_base, en_n, dom))
    rows.append(("es", "en", "salbutamol", "albuterol (salbutamol)", "medical"))
    return rows
