"""Real-time word-by-word bilingual EN <-> ES streaming STT using sherpa-onnx Zipformer2."""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from whisperlivekit.interpreter.engines import InterpreterResult, LocalInterpreterEngine, _guess_en_or_es
from whisperlivekit.interpreter.medications import repair_medication_stt
from whisperlivekit.interpreter.model_pack import ensure_model_pack, find_local_zipformer_dir

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

logger = logging.getLogger(__name__)

ZIPFORMER_EN_REPO = "csukuangfj/sherpa-onnx-streaming-zipformer-en-kroko-2025-08-06"
ZIPFORMER_ES_REPO = "csukuangfj/sherpa-onnx-streaming-zipformer-es-kroko-2025-08-06"

_EN_MODEL_FILES = (
    "encoder.onnx",
    "decoder.onnx",
    "joiner.onnx",
    "tokens.txt",
)
_ES_MODEL_FILES = (
    "encoder.onnx",
    "decoder.onnx",
    "joiner.onnx",
    "tokens.txt",
)

TARGET_SAMPLE_RATE = 16000
_MIN_LOCK_SAMPLES = 12000   # 0.75 s
_MAX_DUAL_SAMPLES = 24000   # 1.50 s
_PARTIAL_EMIT_INTERVAL_S = 0.06
_PARTIAL_TRANS_INTERVAL_S = 0.22

_CORE_HOTWORDS_EN = (
    "paracetamol", "acetaminophen", "ibuprofen", "amoxicillin", "metformin",
    "omeprazole", "lisinopril", "losartan", "albuterol", "insulin", "prednisone",
    "gabapentin", "azithromycin", "atorvastatin", "levothyroxine", "naproxen",
    "copay", "deductible", "subpoena", "arraignment", "allergic", "dosage",
)
_CORE_HOTWORDS_ES = (
    "paracetamol", "acetaminofen", "ibuprofeno", "amoxicilina", "metformina",
    "omeprazol", "losartan", "salbutamol", "insulina", "prednisona",
    "gabapentina", "azitromicina", "copago", "deducible", "aseguranza",
    "calentura", "gripa", "alergia", "receta", "audiencia", "fianza",
)


def encode_hotword_bpe(phrase: str, vocab_set: set[str]) -> str:
    """Encode a word or short phrase into BPE tokens present in Zipformer's tokens.txt."""
    tokens_out: List[str] = []
    for word in (phrase or "").strip().split():
        s = "\u2581" + re.sub(r"[^\wáéíóúüñ'-]", "", word.lower())
        if len(s) <= 1:
            return ""
        i = 0
        while i < len(s):
            matched = None
            for end in range(len(s), i, -1):
                cand = s[i:end]
                if cand in vocab_set:
                    matched = cand
                    i = end
                    break
            if matched is None:
                return ""
            tokens_out.append(matched)
    return " ".join(tokens_out)


def build_hotwords_string(
    phrases: List[str], vocab_set: set[str], score: float = 1.6, max_items: int = 40
) -> str:
    """Format deduplicated BPE hotword lines for sherpa-onnx create_stream()."""
    if not vocab_set or not phrases:
        return ""
    lines: List[str] = []
    seen: set[str] = set()
    for p in phrases:
        clean = " ".join((p or "").split()).strip()
        if len(clean) < 3 or len(clean) > 36:
            continue
        key = clean.lower()
        if key in seen:
            continue
        seen.add(key)
        encoded = encode_hotword_bpe(clean, vocab_set)
        if encoded:
            lines.append(f"{encoded} :{score:.1f}")
            if len(lines) >= max_items:
                break
    return "\n".join(lines)


def _load_vocab_tokens(tokens_path: Path) -> set[str]:
    try:
        return {
            line.split()[0]
            for line in tokens_path.read_text(encoding="utf-8", errors="replace").splitlines()
            if line.strip()
        }
    except Exception:
        return set()

_EN_LEXICON = frozenset({
    "the", "and", "that", "have", "for", "not", "with", "you", "this", "but",
    "his", "from", "they", "say", "her", "she", "will", "one", "all", "would",
    "there", "their", "what", "out", "about", "who", "get", "which", "when", "make",
    "can", "like", "time", "just", "know", "take", "into", "year", "your", "good",
    "some", "could", "them", "see", "other", "than", "then", "now", "look", "only",
    "come", "over", "think", "also", "back", "after", "use", "two", "how", "our",
    "work", "first", "well", "way", "even", "new", "want", "because", "any", "these",
    "give", "day", "most", "please", "thank", "thanks", "hello", "yes", "doctor",
    "pain", "breath", "chest", "medication", "medicine", "appointment", "insurance",
    "blood", "pressure", "symptoms", "allergic", "taking", "need", "help", "feeling",
    "are", "was", "were", "has", "had", "been", "does", "did", "today", "here",
    "i", "it", "is", "to", "of", "in", "on", "at", "by", "we", "he", "my",
    "she", "so", "if", "or", "up", "got", "very", "much", "still", "because",
    "right", "okay", "yeah", "actually", "really", "probably", "everything",
    "an", "whatever", "possible", "should", "behind", "slightly", "concerns",
    "wants", "happened", "myself", "wife", "children", "something", "another",
    "interpreter", "message", "speaker", "side", "target", "language", "saw",
})

_ES_LEXICON = frozenset({
    "que", "los", "las", "una", "uno", "para", "con", "por", "como", "pero",
    "sus", "les", "del", "esta", "este", "esto", "ese", "esa", "eso", "muy",
    "mas", "sin", "sobre", "entre", "hasta", "desde", "todo", "toda", "todos", "todas",
    "bien", "aqui", "ahora", "donde", "cuando", "quien", "cual", "porque", "hola",
    "gracias", "buenos", "buenas", "tardes", "noches", "dias", "favor", "tengo", "tiene",
    "estoy", "esta", "estan", "puedo", "puede", "pueden", "quiero", "quiere", "necesito",
    "necesita", "siento", "siente", "dolor", "pecho", "aire", "falta", "cabeza", "espalda",
    "pastillas", "medicamento", "medicina", "receta", "cita", "medico", "doctora", "seguro",
    "presion", "sangre", "mareos", "fiebre", "garganta", "estomago", "alergia", "alergico",
    "favor", "senor", "senora", "usted", "ustedes", "nosotros", "ellos", "ellas", "mi", "tu",
    "su", "hay", "fue", "era", "son", "ser", "hacer", "decir", "tomar", "llamar",
})

_ES_ACCENTS_RE = re.compile(r"[áéíóúüñ¿¡]", re.I)
_EN_CONTRACT_RE = re.compile(r"\b[a-z]+(?:'t|'s|'re|'ve|'ll|'m|'d)\b", re.I)


def _strip_accents(text: str) -> str:
    return (
        text.lower()
        .replace("á", "a")
        .replace("é", "e")
        .replace("í", "i")
        .replace("ó", "o")
        .replace("ú", "u")
        .replace("ü", "u")
        .replace("ñ", "n")
    )


def _score_english_hypothesis(text: str) -> int:
    if not text:
        return -5
    lower = text.lower()
    words = re.findall(r"[a-z]+", lower)
    if not words:
        return -5
    en_hits = sum(1 for w in words if w in _EN_LEXICON)
    es_hits = sum(1 for w in words if w in _ES_LEXICON and w not in _EN_LEXICON)
    contractions = len(_EN_CONTRACT_RE.findall(lower))
    accents = len(_ES_ACCENTS_RE.findall(lower))
    return (en_hits * 2) + contractions - (es_hits * 2) - (accents * 3) + min(len(words), 4)


def _score_spanish_hypothesis(text: str) -> int:
    if not text:
        return -5
    accents = len(_ES_ACCENTS_RE.findall(text))
    words = re.findall(r"[a-z]+", _strip_accents(text))
    if not words:
        return -5
    es_hits = sum(1 for w in words if w in _ES_LEXICON)
    en_hits = sum(1 for w in words if w in _EN_LEXICON and w not in _ES_LEXICON)
    morph = sum(
        1
        for w in words
        if len(w) >= 5 and w.endswith(("cion", "siones", "mente", "ando", "iendo", "ar", "er", "ir"))
    )
    return (es_hits * 2) + (accents * 3) + morph - (en_hits * 2) + min(len(words), 4)


def choose_bilingual_language(en_text: str, es_text: str) -> Tuple[str, int]:
    """Compare EN vs ES streaming hypotheses and return (lang, confidence_margin)."""
    en_clean = (en_text or "").strip()
    es_clean = (es_text or "").strip()
    en_score = _score_english_hypothesis(en_clean)
    es_score = _score_spanish_hypothesis(es_clean)

    # Guard: Zipformer-ES can transcribe short English openers phonetically before
    # Zipformer-EN emits tokens. Never let ES outrank EN on English-only text.
    if es_clean and not _ES_ACCENTS_RE.search(es_clean):
        es_words = re.findall(r"[a-z]+", es_clean.lower())
        es_lex = sum(1 for w in es_words if w in _ES_LEXICON and w not in _EN_LEXICON)
        en_lex_in_es = sum(1 for w in es_words if w in _EN_LEXICON and w not in _ES_LEXICON)
        if en_lex_in_es > es_lex or _EN_CONTRACT_RE.search(es_clean.lower()):
            return "en", max(2, en_lex_in_es - es_lex + 1)

    if not en_clean and es_clean:
        es_words = re.findall(r"[a-z]+", _strip_accents(es_clean))
        es_lex = sum(1 for w in es_words if w in _ES_LEXICON)
        has_es_acc = bool(_ES_ACCENTS_RE.search(es_clean))
        if es_lex == 0 and not has_es_acc:
            return "en", 0

    if en_score == es_score:
        # Fallback tie-breaker using combined stopword/punctuation cues
        best = _guess_en_or_es(f"{en_clean} {es_clean}")
        return best, 0
    if es_score > en_score:
        return "es", es_score - en_score
    return "en", en_score - es_score


def _extract_committable_clause(tail: str) -> Optional[Tuple[str, str]]:
    """Split a ready completed clause from tail, keeping a trailing stability buffer."""
    s = tail.strip()
    if len(s) < 28:
        return None

    # 1. Prefer clear sentence boundaries with >= 12 chars of following text
    for m in re.finditer(r"[.?!](?:\s+|$)", s):
        end_idx = m.end()
        if end_idx >= 14 and (len(s) - end_idx) >= 12:
            clause = s[:end_idx].strip()
            rest = s[end_idx:].strip()
            if clause:
                return clause, rest

    # 2. For long unpunctuated continuous speech (disclaimers/monologues), prefer comma/semicolon
    # boundaries before falling back to spaces, keeping >= 20 trailing chars buffered.
    if len(s) >= 180:
        cut_limit = len(s) - 20
        comma_at = max(s.rfind(", ", 95, cut_limit), s.rfind("; ", 95, cut_limit))
        if comma_at > 0:
            clause = s[: comma_at + 1].strip()
            rest = s[comma_at + 1 :].strip()
            if clause:
                return clause, rest
        split_at = s.rfind(" ", 110, cut_limit)
        if split_at > 0:
            clause = s[:split_at].strip()
            rest = s[split_at:].strip()
            if clause:
                return clause, rest

    return None


@dataclass
class _TurnTransState:
    src_lang: str = "en"
    committed_src_text: str = ""
    committed_translations: List[str] = field(default_factory=list)
    last_tail_src: str = ""
    last_tail_tgt: str = ""


@dataclass
class _ChannelStreamState:
    en_stream: Any
    es_stream: Any
    speech_samples: int = 0
    locked_lang: Optional[str] = None
    last_raw_text: str = ""
    committed_src_text: str = ""
    committed_translations: List[str] = field(default_factory=list)
    last_tail_src: str = ""
    last_tail_tgt: str = ""
    last_tail_trans_at: float = 0.0
    last_emit_at: float = 0.0
    last_stt_ms: int = 0
    last_translate_ms: int = 0


def _normalize_asr_case(text: str, lang: str) -> str:
    """Convert ALL-CAPS streaming ASR hypotheses (e.g. Zipformer EN) to natural sentence case."""
    s = " ".join((text or "").split()).strip()
    if not s:
        return s
    upper = sum(1 for c in s if c.isupper())
    lower = sum(1 for c in s if c.islower())
    if upper > max(3, lower * 2):
        s = s.lower()
        s = re.sub(r"(^|[.?!]\s+)([a-záéíóúñ])", lambda m: m.group(1) + m.group(2).upper(), s)
        if lang == "en":
            s = re.sub(r"\bi(?=(?:'(?:m|ve|ll|d))?\b)", "I", s)
            s = re.sub(r"\b(mr|mrs|ms|dr)\b\.?", lambda m: m.group(1).capitalize() + ".", s)
    return s


def _load_zipformer_recognizer(
    model_dir: Path,
    encoder_name: str,
    decoder_name: str,
    joiner_name: str,
    num_threads: int = 2,
) -> Any:
    import sherpa_onnx

    base_kwargs = dict(
        tokens=str(model_dir / "tokens.txt"),
        encoder=str(model_dir / encoder_name),
        decoder=str(model_dir / decoder_name),
        joiner=str(model_dir / joiner_name),
        num_threads=num_threads,
        sample_rate=TARGET_SAMPLE_RATE,
        feature_dim=80,
        provider="cpu",
    )
    beam_kwargs = dict(
        **base_kwargs,
        decoding_method="modified_beam_search",
        max_active_paths=4,
        hotwords_score=1.5,
    )
    for kwargs in (beam_kwargs, dict(**base_kwargs, decoding_method="greedy_search")):
        for mtype in ("zipformer2", "zipformer", None):
            try:
                if mtype:
                    return sherpa_onnx.OnlineRecognizer.from_transducer(**kwargs, model_type=mtype)
                return sherpa_onnx.OnlineRecognizer.from_transducer(**kwargs)
            except Exception:
                continue
    return sherpa_onnx.OnlineRecognizer.from_transducer(**base_kwargs, decoding_method="greedy_search")


class BilingualZipformerEngine:
    """Thread-safe dual Zipformer EN/ES streaming ASR with turn-locked language & clause MT."""

    def __init__(self, local_engine: LocalInterpreterEngine) -> None:
        self._local_engine = local_engine
        self._lock = threading.Lock()
        self._trans_lock = threading.Lock()
        self._en_recognizer: Any = None
        self._es_recognizer: Any = None
        self._en_vocab: set[str] = set()
        self._es_vocab: set[str] = set()
        self._states: Dict[str, _ChannelStreamState] = {}
        self._trans_states: Dict[str, _TurnTransState] = {}

    @staticmethod
    def _download_hf_fallback(repo_id: str, patterns: Tuple[str, ...]) -> Path:
        import huggingface_hub

        try:
            return Path(
                huggingface_hub.snapshot_download(
                    repo_id, allow_patterns=list(patterns), local_files_only=True
                )
            )
        except Exception:
            return Path(
                huggingface_hub.snapshot_download(
                    repo_id, allow_patterns=list(patterns)
                )
            )

    def ensure_loaded(
        self,
        need_translation: bool = True,
        local_translator: str = "opus",
        status_cb: Optional[Callable[[str], None]] = None,
    ) -> None:
        with self._lock:
            if self._en_recognizer is None or self._es_recognizer is None:
                en_dir = find_local_zipformer_dir("en")
                es_dir = find_local_zipformer_dir("es")
                if en_dir is None or es_dir is None:
                    ensure_model_pack(status_cb=status_cb)
                    en_dir = find_local_zipformer_dir("en")
                    es_dir = find_local_zipformer_dir("es")

                if self._en_recognizer is None:
                    if status_cb:
                        status_cb(
                            "Cargando voz Inglés desde el equipo..."
                            if en_dir is not None
                            else "Descargando Zipformer streaming Inglés (única vez)..."
                        )
                    if en_dir is None:
                        en_dir = self._download_hf_fallback(ZIPFORMER_EN_REPO, _EN_MODEL_FILES)
                    self._en_vocab = _load_vocab_tokens(en_dir / "tokens.txt")
                    self._en_recognizer = _load_zipformer_recognizer(
                        en_dir, _EN_MODEL_FILES[0], _EN_MODEL_FILES[1], _EN_MODEL_FILES[2], num_threads=2
                    )

                if self._es_recognizer is None:
                    if status_cb:
                        status_cb(
                            "Cargando voz Español desde el equipo..."
                            if es_dir is not None
                            else "Descargando Zipformer streaming Español (única vez)..."
                        )
                    if es_dir is None:
                        es_dir = self._download_hf_fallback(ZIPFORMER_ES_REPO, _ES_MODEL_FILES)
                    self._es_vocab = _load_vocab_tokens(es_dir / "tokens.txt")
                    self._es_recognizer = _load_zipformer_recognizer(
                        es_dir, _ES_MODEL_FILES[0], _ES_MODEL_FILES[1], _ES_MODEL_FILES[2], num_threads=2
                    )

        if need_translation:
            self._local_engine.ensure_translator_loaded(
                local_translator=local_translator,
                status_cb=status_cb,
            )

    def reset_all(self) -> None:
        with self._lock:
            self._states.clear()
        with self._trans_lock:
            self._trans_states.clear()

    def translate_incremental(
        self,
        turn_id: str,
        raw_text: str,
        src_lang: str,
        is_final: bool,
        local_translator: str = "opus",
        memory: Optional[Any] = None,
    ) -> Tuple[str, int]:
        """Thread-safe incremental clause translation isolated from the STT decode lock."""
        cleaned = " ".join((raw_text or "").split()).strip()
        if not cleaned:
            if is_final:
                with self._trans_lock:
                    self._trans_states.pop(turn_id, None)
            return "", 0

        tgt_lang = "es" if src_lang == "en" else "en"
        total_ms = 0
        with self._trans_lock:
            st = self._trans_states.get(turn_id)
            if st is None or st.src_lang != src_lang:
                st = _TurnTransState(src_lang=src_lang)
                self._trans_states[turn_id] = st

            if st.committed_src_text and not cleaned.startswith(st.committed_src_text):
                st.committed_src_text = ""
                st.committed_translations.clear()
                st.last_tail_src = ""
                st.last_tail_tgt = ""

            tail_text = cleaned[len(st.committed_src_text):].strip() if st.committed_src_text else cleaned

            while True:
                split = _extract_committable_clause(tail_text)
                if split is None:
                    break
                clause, rest = split
                clause_tgt, c_ms = self._translate_piece(
                    clause,
                    src_lang,
                    tgt_lang,
                    is_final=True,
                    local_translator=local_translator,
                    memory=memory,
                    use_exact_cache=True,
                )
                total_ms += c_ms
                if clause_tgt:
                    st.committed_translations.append(clause_tgt)
                st.committed_src_text = (
                    f"{st.committed_src_text} {clause}".strip()
                    if st.committed_src_text
                    else clause
                )
                tail_text = rest
                st.last_tail_src = ""
                st.last_tail_tgt = ""

            if is_final:
                if tail_text:
                    tail_tgt, t_ms = self._translate_piece(
                        tail_text,
                        src_lang,
                        tgt_lang,
                        is_final=True,
                        local_translator=local_translator,
                        memory=memory,
                        use_exact_cache=True,
                    )
                    total_ms += t_ms
                else:
                    tail_tgt = ""
            else:
                if tail_text:
                    if tail_text != st.last_tail_src:
                        tail_tgt, t_ms = self._translate_piece(
                            tail_text,
                            src_lang,
                            tgt_lang,
                            is_final=False,
                            local_translator=local_translator,
                            memory=memory,
                            use_exact_cache=False,
                        )
                        total_ms += t_ms
                        st.last_tail_src = tail_text
                        st.last_tail_tgt = tail_tgt
                    else:
                        tail_tgt = st.last_tail_tgt
                else:
                    tail_tgt = ""

            parts = [p for p in (*st.committed_translations, tail_tgt) if p]
            translated_full = " ".join(parts).strip()

            if is_final:
                if memory is not None and translated_full:
                    translated_full = memory.apply_learned_terms(cleaned, translated_full, src_lang, tgt_lang)
                self._trans_states.pop(turn_id, None)

            return translated_full, total_ms

    def _build_turn_hotwords(
        self,
        lang: str,
        context_prompt: str = "",
        domain: str = "auto",
        memory: Optional[Any] = None,
    ) -> str:
        vocab = self._en_vocab if lang == "en" else self._es_vocab
        if not vocab:
            return ""
        candidates: List[str] = []
        if context_prompt:
            candidates.extend(p.strip() for p in re.split(r"[,;\n]+", context_prompt) if p.strip())
        if memory is not None:
            try:
                candidates.extend(memory.get_learned_stt_terms(domain, limit=18))
            except Exception:
                pass
        candidates.extend(_CORE_HOTWORDS_EN if lang == "en" else _CORE_HOTWORDS_ES)
        return build_hotwords_string(candidates, vocab, score=1.6, max_items=40)

    def _create_stream_with_hotwords(self, recognizer: Any, hotwords: str) -> Any:
        if hotwords:
            try:
                return recognizer.create_stream(hotwords)
            except Exception:
                pass
        return recognizer.create_stream()

    def _get_or_create_state(
        self,
        source_tag: str,
        context_prompt: str = "",
        domain: str = "auto",
        memory: Optional[Any] = None,
    ) -> _ChannelStreamState:
        state = self._states.get(source_tag)
        if state is None:
            en_hw = self._build_turn_hotwords("en", context_prompt, domain, memory)
            es_hw = self._build_turn_hotwords("es", context_prompt, domain, memory)
            state = _ChannelStreamState(
                en_stream=self._create_stream_with_hotwords(self._en_recognizer, en_hw),
                es_stream=self._create_stream_with_hotwords(self._es_recognizer, es_hw),
            )
            self._states[source_tag] = state
        return state

    def _decode_stream(self, recognizer: Any, stream: Any) -> str:
        while recognizer.is_ready(stream):
            recognizer.decode_stream(stream)
        return str(recognizer.get_result(stream)).strip()

    def _translate_piece(
        self,
        piece: str,
        src_lang: str,
        tgt_lang: str,
        is_final: bool,
        local_translator: str,
        memory: Optional[Any],
        use_exact_cache: bool,
    ) -> Tuple[str, int]:
        cleaned = piece.strip()
        if not cleaned:
            return "", 0
        if use_exact_cache and memory is not None:
            cached = memory.lookup_exact_phrase(cleaned, src_lang, tgt_lang)
            if cached is not None:
                return cached, 0

        t0 = time.perf_counter()
        translated = self._local_engine.translate_clause(
            cleaned,
            src_lang,
            tgt_lang,
            is_final=is_final,
            local_translator=local_translator,
        )
        if memory is not None and translated:
            translated = memory.apply_learned_terms(cleaned, translated, src_lang, tgt_lang)
        ms = int(round((time.perf_counter() - t0) * 1000))
        return translated, ms

    def process_chunk(
        self,
        source_tag: str,
        chunk_16k: np.ndarray,
        is_turn_end: bool,
        translate: bool = True,
        local_translator: str = "opus",
        memory: Optional[Any] = None,
        status_cb: Optional[Callable[[str], None]] = None,
        context_prompt: str = "",
        domain: str = "auto",
    ) -> Optional[InterpreterResult]:
        self.ensure_loaded(
            need_translation=translate,
            local_translator=local_translator,
            status_cb=status_cb,
        )

        with self._lock:
            state = self._get_or_create_state(
                source_tag,
                context_prompt=context_prompt,
                domain=domain,
                memory=memory,
            )
            t_stt0 = time.perf_counter()

            samples = np.asarray(chunk_16k, dtype=np.float32).reshape(-1)
            if len(samples) > 0:
                state.speech_samples += len(samples)
                if state.locked_lang in (None, "en"):
                    state.en_stream.accept_waveform(TARGET_SAMPLE_RATE, samples)
                if state.locked_lang in (None, "es"):
                    state.es_stream.accept_waveform(TARGET_SAMPLE_RATE, samples)

            if is_turn_end:
                tail_pad = np.zeros(12800, dtype=np.float32)  # 0.8 s flush tail
                if state.locked_lang in (None, "en"):
                    state.en_stream.accept_waveform(TARGET_SAMPLE_RATE, tail_pad)
                    state.en_stream.input_finished()
                if state.locked_lang in (None, "es"):
                    state.es_stream.accept_waveform(TARGET_SAMPLE_RATE, tail_pad)
                    state.es_stream.input_finished()

            en_text = ""
            es_text = ""
            if state.locked_lang == "en":
                en_text = self._decode_stream(self._en_recognizer, state.en_stream)
            elif state.locked_lang == "es":
                es_text = self._decode_stream(self._es_recognizer, state.es_stream)
            else:
                en_text = self._decode_stream(self._en_recognizer, state.en_stream)
                es_text = self._decode_stream(self._es_recognizer, state.es_stream)
                cand_lang, margin = choose_bilingual_language(en_text, es_text)
                cand_text = es_text if cand_lang == "es" else en_text
                cand_words = re.findall(r"[a-z]+", _strip_accents(cand_text))
                es_only_hits = sum(1 for w in cand_words if w in _ES_LEXICON and w not in _EN_LEXICON)
                en_only_hits = sum(1 for w in cand_words if w in _EN_LEXICON and w not in _ES_LEXICON)
                can_lock_es = cand_lang != "es" or (
                    len(cand_words) >= 2
                    and (es_only_hits > 0 or bool(_ES_ACCENTS_RE.search(cand_text)))
                    and en_only_hits == 0
                )
                if (
                    (state.speech_samples >= _MIN_LOCK_SAMPLES and margin >= 2 and can_lock_es)
                    or (state.speech_samples >= _MAX_DUAL_SAMPLES and can_lock_es)
                ):
                    state.locked_lang = cand_lang

            stt_ms = int(round((time.perf_counter() - t_stt0) * 1000))
            state.last_stt_ms = stt_ms

            detected_lang = state.locked_lang
            if detected_lang is None:
                detected_lang, _ = choose_bilingual_language(en_text, es_text)

            chosen_raw = en_text if detected_lang == "en" else es_text
            if is_turn_end and chosen_raw:
                # Final sanity check prevents Zipformer-ES from mislabeling English audio as ES
                if detected_lang == "es" and (
                    _score_english_hypothesis(chosen_raw) > _score_spanish_hypothesis(chosen_raw) + 1
                ):
                    detected_lang = "en"
                elif detected_lang == "en" and (
                    _score_spanish_hypothesis(chosen_raw) > _score_english_hypothesis(chosen_raw) + 1
                ):
                    detected_lang = "es"

            raw_text = _normalize_asr_case(chosen_raw, detected_lang)
            raw_text = repair_medication_stt(raw_text, detected_lang, is_final=is_turn_end)

            now = time.monotonic()
            if not is_turn_end:
                if not raw_text:
                    return None
                if raw_text == state.last_raw_text and (now - state.last_emit_at) < 0.5:
                    return None
                if (now - state.last_emit_at) < _PARTIAL_EMIT_INTERVAL_S:
                    return None

            state.last_raw_text = raw_text
            state.last_emit_at = now

            if is_turn_end and not raw_text:
                self._states.pop(source_tag, None)
                return None

            translated_full = ""
            translate_ms = 0
            if translate and raw_text:
                translated_full, translate_ms = self.translate_incremental(
                    f"sync-{source_tag}",
                    raw_text,
                    detected_lang,
                    is_final=is_turn_end,
                    local_translator=local_translator,
                    memory=memory,
                )

            en_out = raw_text if detected_lang == "en" else translated_full
            es_out = raw_text if detected_lang == "es" else translated_full

            result = InterpreterResult(
                detected_lang=detected_lang,
                original=raw_text,
                translation=translated_full,
                en_text=en_out,
                es_text=es_out,
                stt_ms=stt_ms,
                translate_ms=translate_ms or state.last_translate_ms,
            )
            if translate_ms > 0:
                state.last_translate_ms = translate_ms

            if is_turn_end:
                self._states.pop(source_tag, None)

            return result
