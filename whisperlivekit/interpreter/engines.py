"""Local (free, offline-capable) and optional OpenAI-compatible API engines for EN <-> ES."""

from __future__ import annotations

import base64
import importlib.util
import io
import json
import logging
import os
import re
import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import numpy as np

from whisperlivekit.interpreter.domains import (
    apply_local_glossary,
    build_api_translate_system_prompt,
    build_gemini_instruction,
    build_stt_prompt,
    normalize_spanish_regionalisms,
)
from whisperlivekit.interpreter.medications import repair_medication_stt
from whisperlivekit.interpreter.model_pack import ensure_model_pack, find_local_opus_root

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

logger = logging.getLogger(__name__)

_NLLB_CODES = {
    "en": "eng_Latn",
    "es": "spa_Latn",
}

_OPUS_REPOS = {
    ("en", "es"): "Helsinki-NLP/opus-mt-en-es",
    ("es", "en"): "Helsinki-NLP/opus-mt-es-en",
}


def _cpu_threads() -> int:
    """Use physical-core count (capped at 4) to avoid starving browser/call audio."""
    logical = os.cpu_count() or 4
    return max(2, min(4, logical // 2 if logical >= 4 else logical))


def _cache_root() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / ".cache"))
    return base / "WhisperLiveKit"

_EN_STOPWORDS = frozenset({
    "the", "and", "is", "are", "was", "were", "you", "your", "for", "that",
    "this", "with", "have", "has", "not", "can", "will", "what", "when",
    "where", "please", "thank", "thanks", "hello", "yes", "no", "need", "help",
})
_ES_STOPWORDS = frozenset({
    "el", "la", "los", "las", "un", "una", "de", "del", "que", "en", "con",
    "por", "para", "como", "pero", "si", "sí", "no", "hola", "gracias",
    "buenos", "buenas", "necesito", "puede", "tengo", "estoy", "está", "qué",
})

_HALLUCINATIONS = (
    "subtítulos realizados por",
    "subtitles by",
    "amara.org",
    "gracias por ver",
    "thanks for watching",
    "thank you for watching",
    "suscríbete",
    "subscribe",
)


def _guess_en_or_es(text: str) -> str:
    """Fast tie-breaker between English and Spanish for short phrases."""
    lower = text.lower()
    if any(ch in lower for ch in ("á", "é", "í", "ó", "ú", "ü", "ñ", "¿", "¡")):
        return "es"
    words = re.findall(r"[a-z]+", lower)
    es_hits = sum(1 for w in words if w in _ES_STOPWORDS)
    en_hits = sum(1 for w in words if w in _EN_STOPWORDS)
    if es_hits > en_hits:
        return "es"
    if en_hits > es_hits:
        return "en"
    return "en"


def _normalize_bilingual_lang(raw_lang: Optional[str], text: str, all_probs=None) -> str:
    """Restrict detected language strictly to 'en' or 'es'."""
    if raw_lang:
        norm = raw_lang.strip().lower()
        if norm in ("en", "english"):
            return "en"
        if norm in ("es", "spanish", "español"):
            return "es"

    if all_probs:
        probs = {lang: prob for lang, prob in all_probs if lang in ("en", "es")}
        if probs:
            en_p = probs.get("en", 0.0)
            es_p = probs.get("es", 0.0)
            if abs(en_p - es_p) >= 0.05:
                return "es" if es_p > en_p else "en"

    return _guess_en_or_es(text)


def _is_hallucination(text: str, avg_no_speech_prob: float) -> bool:
    cleaned = text.strip()
    if not cleaned:
        return True
    if len(re.sub(r"[\W_]+", "", cleaned)) == 0:
        return True
    lower = cleaned.lower()
    if any(h in lower for h in _HALLUCINATIONS):
        return True
    if avg_no_speech_prob > 0.8 and len(cleaned.split()) <= 4:
        return True
    return False


@dataclass
class InterpreterResult:
    detected_lang: str  # "en" or "es"
    original: str
    translation: str
    en_text: str
    es_text: str
    stt_ms: int = 0
    translate_ms: int = 0


class LocalInterpreterEngine:
    """100% free local CPU EN <-> ES translator: Opus-MT int8 (with NLLB int8 fallback)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._opus_models: Dict[tuple[str, str], tuple] = {}
        self._nllb_translator = None
        self._nllb_tokenizers: Dict[str, object] = {}

    def _ensure_opus_loaded(self, status_cb: Optional[Callable[[str], None]] = None) -> None:
        import ctranslate2
        from transformers import AutoTokenizer

        threads = _cpu_threads()
        root = find_local_opus_root()
        if root is None:
            ensure_model_pack(status_cb=status_cb)
            root = find_local_opus_root()
        if root is None:
            root = _cache_root() / "ct2_opus_mt"

        for pair, repo_id in _OPUS_REPOS.items():
            if pair in self._opus_models:
                continue
            pair_name = f"{pair[0]}-{pair[1]}"
            model_dir = root / pair_name
            tok_dir = root / f"{pair_name}-tok"
            if not (model_dir / "model.bin").is_file():
                if importlib.util.find_spec("torch") is None:
                    raise RuntimeError(
                        "No se encontró el paquete de modelos Opus-MT en el equipo y tampoco hay descarga "
                        "desde GitHub Releases disponible. Verifica tu conexión a internet o coloca la carpeta "
                        "'models' junto a Interpret-AtEase.exe."
                    )
                if status_cb:
                    status_cb(f"Optimizando traductor rápido {pair_name.upper()} (int8, única vez)...")
                model_dir.mkdir(parents=True, exist_ok=True)
                converter = ctranslate2.converters.TransformersConverter(repo_id)
                converter.convert(str(model_dir), quantization="int8", force=True)
            if tok_dir.is_dir():
                tokenizer = AutoTokenizer.from_pretrained(str(tok_dir))
            else:
                if status_cb:
                    status_cb(f"Descargando tokenizador {pair_name.upper()}...")
                tokenizer = AutoTokenizer.from_pretrained(repo_id)
                tok_dir.mkdir(parents=True, exist_ok=True)
                tokenizer.save_pretrained(str(tok_dir))
            translator = ctranslate2.Translator(
                str(model_dir),
                device="cpu",
                compute_type="int8",
                intra_threads=threads,
                inter_threads=1,
            )
            self._opus_models[pair] = (translator, tokenizer)

    def _ensure_nllb_loaded(self, status_cb: Optional[Callable[[str], None]] = None) -> None:
        if self._nllb_translator is not None:
            return
        if status_cb:
            status_cb("Cargando traductor local NLLB-200 (int8)...")
        import ctranslate2
        import huggingface_hub

        try:
            from transformers import NllbTokenizerFast as NllbTokenizer
        except ImportError:
            from transformers import AutoTokenizer as NllbTokenizer

        threads = _cpu_threads()
        local_dir = huggingface_hub.snapshot_download("entai2965/nllb-200-distilled-600M-ctranslate2")
        self._nllb_translator = ctranslate2.Translator(
            local_dir,
            device="cpu",
            compute_type="int8",
            intra_threads=threads,
            inter_threads=1,
        )
        for lang, code in _NLLB_CODES.items():
            self._nllb_tokenizers[code] = NllbTokenizer.from_pretrained(
                "facebook/nllb-200-distilled-600M",
                src_lang=code,
                clean_up_tokenization_spaces=True,
            )

    def ensure_translator_loaded(
        self,
        local_translator: str = "opus",
        status_cb: Optional[Callable[[str], None]] = None,
    ) -> None:
        """Load only the fast local EN <-> ES translator (without loading Whisper)."""
        with self._lock:
            if local_translator == "opus":
                try:
                    self._ensure_opus_loaded(status_cb=status_cb)
                    return
                except Exception as exc:
                    logger.warning("No se pudo cargar Opus-MT int8 (%s); usando NLLB int8.", exc)
            self._ensure_nllb_loaded(status_cb=status_cb)

    _SENT_SPLIT_RE = re.compile(r"(?<!\bMr)(?<!\bMrs)(?<!\bMs)(?<!\bDr)(?<!\bSr)(?<!\bSra)(?<=[.?!])\s+")

    def _translate_opus(self, text: str, src_lang: str, tgt_lang: str, is_final: bool) -> str:
        translator, tokenizer = self._opus_models[(src_lang, tgt_lang)]
        cleaned = text.strip()
        segs = [s.strip() for s in self._SENT_SPLIT_RE.split(cleaned) if s.strip()] if is_final else [cleaned]
        if len(segs) <= 1:
            segs = [cleaned]
        batch_tokens = [
            tokenizer.convert_ids_to_tokens(
                tokenizer.encode(seg, truncation=True, max_length=256)
            )
            for seg in segs
        ]
        results = translator.translate_batch(
            batch_tokens,
            beam_size=2 if is_final else 1,
            max_batch_size=len(batch_tokens),
            max_decoding_length=256,
        )
        decoded = []
        for res in results:
            out_tokens = res.hypotheses[0]
            out_ids = tokenizer.convert_tokens_to_ids(out_tokens)
            part = tokenizer.decode(out_ids, skip_special_tokens=True).strip()
            if part:
                decoded.append(part)
        return " ".join(decoded).strip()

    def _translate_nllb(self, text: str, src_lang: str, tgt_lang: str) -> str:
        if not text.strip() or src_lang == tgt_lang:
            return text.strip()
        src_code = _NLLB_CODES[src_lang]
        tgt_code = _NLLB_CODES[tgt_lang]
        tokenizer = self._nllb_tokenizers[src_code]
        encoded = tokenizer(text.strip(), return_tensors=None, truncation=True, max_length=256)
        input_ids = encoded["input_ids"]
        source_tokens = tokenizer.convert_ids_to_tokens(input_ids)
        results = self._nllb_translator.translate_batch(
            [source_tokens],
            target_prefix=[[tgt_code]],
            beam_size=1,
            max_batch_size=1,
            max_decoding_length=256,
        )
        out_tokens = results[0].hypotheses[0]
        if out_tokens and out_tokens[0] == tgt_code:
            out_tokens = out_tokens[1:]
        out_ids = tokenizer.convert_tokens_to_ids(out_tokens)
        return tokenizer.decode(out_ids, skip_special_tokens=True).strip()

    def translate_text(
        self,
        text: str,
        src_lang: str,
        tgt_lang: str,
        is_final: bool = True,
        local_translator: str = "opus",
    ) -> str:
        if not text.strip() or src_lang == tgt_lang:
            return text.strip()
        mt_input = normalize_spanish_regionalisms(text) if (src_lang == "es" and tgt_lang == "en") else text
        if local_translator == "opus" and (src_lang, tgt_lang) in self._opus_models:
            raw_out = self._translate_opus(mt_input, src_lang, tgt_lang, is_final=is_final)
        else:
            if self._nllb_translator is None:
                self._ensure_nllb_loaded()
            raw_out = self._translate_nllb(mt_input, src_lang, tgt_lang)
        return apply_local_glossary(text, raw_out, src_lang, tgt_lang)

    def translate_clause(
        self,
        text: str,
        src_lang: str,
        tgt_lang: str,
        is_final: bool = True,
        local_translator: str = "opus",
    ) -> str:
        """Thread-safe translation helper for streaming STT clause translation."""
        self.ensure_translator_loaded(local_translator=local_translator)
        with self._lock:
            return self.translate_text(
                text,
                src_lang,
                tgt_lang,
                is_final=is_final,
                local_translator=local_translator,
            )


def _to_wav_bytes(audio_f32: np.ndarray, sample_rate: int = 16000) -> bytes:
    """Encode float32 mono audio into 16-bit PCM WAV bytes."""
    clipped = np.clip(audio_f32, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


class ApiInterpreterEngine:
    """Optional OpenAI-compatible API engine (e.g. OpenAI or Groq) for faster cloud inference."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._session: Optional[Any] = None

    def _get_session(self) -> Any:
        import requests

        if self._session is None:
            self._session = requests.Session()
        return self._session

    def close(self) -> None:
        with self._lock:
            if self._session is not None:
                try:
                    self._session.close()
                except Exception:
                    pass
                self._session = None

    def process(
        self,
        audio_f32: np.ndarray,
        base_url: str,
        api_key: str,
        stt_model: str,
        translate_model: str,
        translate: bool = True,
        context_prompt: str = "",
        domain: str = "auto",
        recent_context: str = "",
        memory: Optional[Any] = None,
    ) -> Optional[InterpreterResult]:
        if not api_key.strip():
            raise RuntimeError("Falta la API Key para el modo API. Cambia a modo Local o ingresa una API Key.")

        clean_base = base_url.rstrip("/")
        headers = {"Authorization": f"Bearer {api_key.strip()}"}
        wav_bytes = _to_wav_bytes(audio_f32)
        learned_terms = memory.get_learned_stt_terms(domain) if memory is not None else None

        with self._lock:
            session = self._get_session()
            t0 = time.perf_counter()
            stt_data_form = {
                "model": stt_model,
                "response_format": "verbose_json",
                "temperature": "0",
            }
            stt_prompt = build_stt_prompt(domain, context_prompt, recent_context, learned_terms=learned_terms)
            if stt_prompt:
                stt_data_form["prompt"] = stt_prompt
            stt_resp = session.post(
                f"{clean_base}/audio/transcriptions",
                headers=headers,
                files={"file": ("audio.wav", wav_bytes, "audio/wav")},
                data=stt_data_form,
                timeout=20,
            )
            stt_ms = int(round((time.perf_counter() - t0) * 1000))
            if stt_resp.status_code >= 400:
                raise RuntimeError(f"Error STT API ({stt_resp.status_code}): {stt_resp.text[:220]}")

            stt_data: Dict = stt_resp.json()
            raw_text = (stt_data.get("text") or "").strip()
            if not raw_text or _is_hallucination(raw_text, 0.0):
                return None

            detected_lang = _normalize_bilingual_lang(stt_data.get("language"), raw_text)
            raw_text = repair_medication_stt(raw_text, detected_lang, is_final=True)
            translate_ms = 0
            if translate:
                target_lang = "es" if detected_lang == "en" else "en"
                cached = memory.lookup_exact_phrase(raw_text, detected_lang, target_lang) if memory is not None else None
                if cached is not None:
                    translated = cached
                else:
                    t1 = time.perf_counter()
                    src_name = "English" if detected_lang == "en" else "Spanish"
                    tgt_name = "Spanish" if target_lang == "es" else "English"
                    examples = (
                        memory.retrieve_similar_examples(raw_text, detected_lang, target_lang, limit=4)
                        if memory is not None
                        else None
                    )

                    tr_resp = session.post(
                        f"{clean_base}/chat/completions",
                        headers={**headers, "Content-Type": "application/json"},
                        json={
                            "model": translate_model,
                            "temperature": 0.1,
                            "messages": [
                                {
                                    "role": "system",
                                    "content": build_api_translate_system_prompt(
                                        domain,
                                        src_name,
                                        tgt_name,
                                        context_prompt,
                                        memory_examples=examples,
                                        learned_terms=learned_terms,
                                    ),
                                },
                                {"role": "user", "content": raw_text},
                            ],
                        },
                        timeout=20,
                    )
                    translate_ms = int(round((time.perf_counter() - t1) * 1000))
                    if tr_resp.status_code >= 400:
                        raise RuntimeError(f"Error traducción API ({tr_resp.status_code}): {tr_resp.text[:220]}")

                    tr_data = tr_resp.json()
                    translated = (
                        tr_data.get("choices", [{}])[0]
                        .get("message", {})
                        .get("content", "")
                        .strip()
                    )
                    if memory is not None:
                        translated = memory.apply_learned_terms(raw_text, translated, detected_lang, target_lang)
            else:
                translated = ""

            if detected_lang == "en":
                en_text, es_text = raw_text, translated
            else:
                en_text, es_text = translated, raw_text

            return InterpreterResult(
                detected_lang=detected_lang,
                original=raw_text,
                translation=translated,
                en_text=en_text,
                es_text=es_text,
                stt_ms=stt_ms,
                translate_ms=translate_ms,
            )


class GeminiInterpreterEngine:
    """Google Gemini API engine: direct audio transcription + EN <-> ES translation in 1 call."""

    _BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._session: Optional[Any] = None

    def _get_session(self) -> Any:
        import requests

        if self._session is None:
            self._session = requests.Session()
        return self._session

    def close(self) -> None:
        with self._lock:
            if self._session is not None:
                try:
                    self._session.close()
                except Exception:
                    pass
                self._session = None

    @staticmethod
    def _parse_json_payload(raw_text: str) -> Dict:
        cleaned = raw_text.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
        return json.loads(cleaned)

    def process(
        self,
        audio_f32: np.ndarray,
        api_key: str,
        model: str = "gemini-3.5-flash-lite",
        translate: bool = True,
        context_prompt: str = "",
        domain: str = "auto",
        recent_context: str = "",
        memory: Optional[Any] = None,
    ) -> Optional[InterpreterResult]:
        key = (api_key or "").strip()
        if not key:
            raise RuntimeError("Falta tu Gemini API Key. Ingresala en Config o cambia a modo Local.")

        model_id = (model or "gemini-3.5-flash-lite").strip()
        if model_id in ("gemini-2.5-flash", "gemini-2.0-flash"):
            model_id = "gemini-3.5-flash-lite"
        wav_b64 = base64.b64encode(_to_wav_bytes(audio_f32)).decode("ascii")
        learned_terms = memory.get_learned_stt_terms(domain) if memory is not None else None
        examples = (
            memory.retrieve_similar_examples(recent_context or context_prompt or domain, limit=4)
            if memory is not None
            else None
        )
        instruction = build_gemini_instruction(
            domain,
            translate=translate,
            custom_glossary=context_prompt,
            recent_context=recent_context,
            memory_examples=examples,
            learned_terms=learned_terms,
        )

        gen_cfg: Dict = {
            "temperature": 0.0,
            "responseMimeType": "application/json",
            "responseSchema": {
                "type": "OBJECT",
                "properties": {
                    "has_speech": {"type": "BOOLEAN"},
                    "detected_lang": {"type": "STRING", "enum": ["en", "es"]},
                    "original": {"type": "STRING"},
                    "translation": {"type": "STRING"},
                },
                "required": ["has_speech", "detected_lang", "original", "translation"],
            },
        }
        if "2.5" in model_id:
            gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}

        body = {
            "contents": [
                {
                    "parts": [
                        {"inlineData": {"mimeType": "audio/wav", "data": wav_b64}},
                        {"text": instruction},
                    ]
                }
            ],
            "generationConfig": gen_cfg,
        }

        with self._lock:
            session = self._get_session()
            t0 = time.perf_counter()
            resp = session.post(
                f"{self._BASE_URL}/{model_id}:generateContent",
                headers={"x-goog-api-key": key, "Content-Type": "application/json"},
                json=body,
                timeout=20,
            )
            elapsed_ms = int(round((time.perf_counter() - t0) * 1000))

        if resp.status_code >= 400:
            try:
                err_msg = resp.json().get("error", {}).get("message", resp.text[:220])
            except Exception:
                err_msg = resp.text[:220]
            raise RuntimeError(f"Error Gemini API ({resp.status_code}): {err_msg}")

        data = resp.json()
        candidates = data.get("candidates") or []
        if not candidates:
            return None
        parts = candidates[0].get("content", {}).get("parts") or []
        text_out = "".join(p.get("text", "") for p in parts).strip()
        if not text_out:
            return None

        parsed = self._parse_json_payload(text_out)
        if not parsed.get("has_speech", True):
            return None

        raw_text = (parsed.get("original") or "").strip()
        if not raw_text or _is_hallucination(raw_text, 0.0):
            return None

        detected_lang = _normalize_bilingual_lang(parsed.get("detected_lang"), raw_text)
        raw_text = repair_medication_stt(raw_text, detected_lang, is_final=True)
        translated = (parsed.get("translation") or "").strip() if translate else ""

        if detected_lang == "en":
            en_text, es_text = raw_text, translated
        else:
            en_text, es_text = translated, raw_text

        return InterpreterResult(
            detected_lang=detected_lang,
            original=raw_text,
            translation=translated,
            en_text=en_text,
            es_text=es_text,
            stt_ms=elapsed_ms,
            translate_ms=0,
        )
