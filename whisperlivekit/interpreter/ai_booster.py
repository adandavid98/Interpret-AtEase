"""Selective, PII-masked background AI text refiner (Groq / OpenAI-compatible & Gemini)."""

from __future__ import annotations

import logging
import re
import threading
import time
from typing import Any, Dict, Optional, Tuple

from whisperlivekit.interpreter.domains import build_api_translate_system_prompt
from whisperlivekit.interpreter.memory import _normalize_phrase

logger = logging.getLogger(__name__)

_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_DATE_RE = re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b")
_PHONE_RE = re.compile(r"(?:\+?1[-.\s]?)?(?:\(\d{3}\)[-.\s]?|\d{3}[-.\s])\d{3}[-.\s]\d{4}\b")
_LONG_NUM_RE = re.compile(r"\b\d{4,}(?:[-/]\d+)*\b")

_DOSAGE_RE = re.compile(
    r"\b\d+(?:[.,]\d+)?\s?(?:mg|mcg|ml|cc|units?|ui|tablets?|pills?|pastillas?|gotas?)\b",
    re.I,
)
_CRITICAL_BOOST_RE = re.compile(
    r"\b(?:911|copay|co-pay|deductible|allerg\w*|blood|chest|pain|warrant|plea|seizure|"
    r"insulin|prescription|antibiotic\w*|medication\w*|symptom\w*|shortness of breath|"
    r"swelling|dizz\w*|nausea|diarrhea|bleed\w*|stroke|heart|epipen|naloxone|narcan|"
    r"arraignment|subpoena|probation|parole|custody|restraining|confidential\w*|"
    r"mandated reporter|suicid\w*|panic attack|policyholder|recorded statement|"
    r"sintoma\w*|dolor\w*|pecho|alerg\w*|receta|deducible|copago|audiencia|fianza|"
    r"insulina|presion|sangr\w*|mareo\w*|hinchazon|convulsion\w*|emergencia|"
    r"gripa|calentura|panza|guata|anginas|bascas|ronchas|salpullido|sarpullido|rasqui[ñn]a|"
    r"aseguranza|biles|r[eé]cipe|soponcio|patat[uú]s|vah[ií]do|corrientazo|zafadura|"
    r"chich[oó]n|moret[oó]n|entumid\w*|mamila|pacha|tetero|soltura|estre[ñn]id\w*|"
    r"constipad\w*|guagua|alivi[ao]r?\w*|fatiga|chucho\w*|"
    r"\w*(?:cillin|cilina|mycin|micina|prazole|prazol|statin|statina|pril|sartan|sart[aá]n|"
    r"dipine|dipino|olol|formin|formina|tidine|tidina|zole|zol|zepam|zolam|xacin|xacino|vir|mab|nib)|"
    r"paracet\w*|acetaminof\w*|acetaminophen|tylenol|tilenol|ibuprof\w*|advil|motrin|naproxen\w*|aleve|"
    r"aspirin\w*|prednison\w*|dexametason\w*|dexamethasone|gabapentin\w*|albuterol|salbutamol|"
    r"benadr[iy]l|difenhidramina|diphenhydramine|zofran|ondansetr[oó]n|ozempic|eliquis|xarelto|"
    r"synthroid|coumadin|zoloft|prozac|lexapro|xanax|ativan|tamiflu|paxlovid)\b",
    re.I,
)


def mask_pii(text: str) -> Tuple[str, Dict[str, str]]:
    """Replace emails, dates, phones, and 4+ digit IDs with reversible tokens."""
    mapping: Dict[str, str] = {}
    counters = {"EMAIL": 0, "DATE": 0, "PHONE": 0, "NUM": 0}

    def _sub(pattern: re.Pattern[str], label: str, src: str) -> str:
        def _repl(m: re.Match[str]) -> str:
            counters[label] += 1
            token = f"[{label}_{counters[label]}]"
            mapping[token] = m.group(0)
            return token

        return pattern.sub(_repl, src)

    out = text or ""
    out = _sub(_EMAIL_RE, "EMAIL", out)
    out = _sub(_DATE_RE, "DATE", out)
    out = _sub(_PHONE_RE, "PHONE", out)
    out = _sub(_LONG_NUM_RE, "NUM", out)
    return out, mapping


def unmask_pii(text: str, mapping: Dict[str, str]) -> str:
    """Restore original PII tokens in translated output."""
    out = text or ""
    for token, original in mapping.items():
        if token in out:
            out = out.replace(token, original)
        else:
            inner = re.escape(token[1:-1])
            out = re.sub(rf"\[\s*{inner}\s*\]", lambda _: original, out, flags=re.I)
    return out


def should_ai_boost(
    source_text: str,
    src_lang: str,
    tgt_lang: str,
    memory: Optional[Any] = None,
) -> bool:
    """Return True only for long, critical, or non-cached turns to preserve API quota."""
    cleaned = (source_text or "").strip()
    if not cleaned or src_lang == tgt_lang:
        return False

    if memory is not None:
        norm = _normalize_phrase(cleaned)
        if norm:
            try:
                with memory._lock:
                    row = memory._conn.execute(
                        """
                        SELECT 1 FROM approved_phrases
                        WHERE src_lang = ? AND tgt_lang = ? AND norm_source = ?
                        """,
                        (src_lang, tgt_lang, norm),
                    ).fetchone()
                if row is not None:
                    return False
            except Exception:
                pass

    words = cleaned.split()
    if len(words) >= 8:
        return True
    if _DOSAGE_RE.search(cleaned) or _CRITICAL_BOOST_RE.search(cleaned):
        return True
    return False


_RETIRED_GEMINI_MODELS = frozenset({"gemini-2.5-flash", "gemini-2.0-flash"})
_RETIRED_GROQ_MODELS = frozenset({"llama-3.1-8b-instant"})


class AIBoosterEngine:
    """Optional background text-only refiner using Groq/OpenAI-compatible or Gemini API."""

    _GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cooldown_until = 0.0
        self._session: Optional[Any] = None

    def _get_session(self) -> Any:
        import requests

        with self._lock:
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
    def resolve_provider_credentials(provider: str, cfg: Dict[str, Any]) -> Tuple[str, str, str]:
        prov = (provider or "groq").strip().lower()
        if prov == "gemini":
            key = (cfg.get("gemini_api_key") or "").strip()
            model = (cfg.get("gemini_model") or "gemini-3.5-flash-lite").strip()
            if model in _RETIRED_GEMINI_MODELS:
                model = "gemini-3.5-flash-lite"
            return key, AIBoosterEngine._GEMINI_BASE, model

        key = (cfg.get("api_key") or "").strip()
        base_url = (cfg.get("api_base_url") or "").strip().rstrip("/")
        model = (cfg.get("api_translate_model") or "").strip()
        is_groq = "groq.com" in base_url.lower() or key.startswith("gsk_")
        if not base_url or (key.startswith("gsk_") and "openai.com" in base_url.lower()):
            base_url = "https://api.groq.com/openai/v1"
        if is_groq:
            if (
                not model
                or model in _RETIRED_GROQ_MODELS
                or model.startswith(("gpt-4", "gpt-3.5", "o1", "o3"))
            ):
                model = "openai/gpt-oss-20b"
        elif not model:
            model = "gpt-4o-mini"
        return key, base_url, model

    @staticmethod
    def missing_key_error(provider: str, cfg: Dict[str, Any]) -> Optional[str]:
        prov = (provider or "groq").strip().lower()
        key, _, _ = AIBoosterEngine.resolve_provider_credentials(prov, cfg)
        if not key:
            label = "Gemini API Key" if prov == "gemini" else "API Key (Groq / OpenAI)"
            return f"Falta configurar tu {label} en Config para usar Refuerzo IA."
        return None

    def _request_refinement(
        self,
        cleaned: str,
        src_lang: str,
        tgt_lang: str,
        prov: str,
        cfg: Dict[str, Any],
        domain: str = "auto",
        memory: Optional[Any] = None,
    ) -> Tuple[Optional[str], int, str]:
        import requests

        key, endpoint_base, model = self.resolve_provider_credentials(prov, cfg)
        if not key:
            return None, 0, "Sin configurar"

        masked_src, pii_map = mask_pii(cleaned)
        examples = (
            memory.retrieve_similar_examples(cleaned, src_lang=src_lang, tgt_lang=tgt_lang, limit=3)
            if memory is not None
            else None
        )
        learned_terms = memory.get_learned_stt_terms(domain) if memory is not None else None
        src_name = "English" if src_lang == "en" else "Spanish"
        tgt_name = "Spanish" if tgt_lang == "es" else "English"
        system_prompt = build_api_translate_system_prompt(
            domain,
            src_name,
            tgt_name,
            custom_glossary=cfg.get("context_prompt", ""),
            memory_examples=examples,
            learned_terms=learned_terms,
        )

        t0 = time.perf_counter()
        try:
            session = self._get_session()
            if prov == "gemini":
                gen_cfg: Dict[str, Any] = {"temperature": 0.0}
                if "2.5" in model:
                    gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}
                resp = session.post(
                    f"{endpoint_base}/{model}:generateContent",
                    headers={"x-goog-api-key": key, "Content-Type": "application/json"},
                    json={
                        "systemInstruction": {"parts": [{"text": system_prompt}]},
                        "contents": [{"role": "user", "parts": [{"text": masked_src}]}],
                        "generationConfig": gen_cfg,
                    },
                    timeout=6,
                )
            else:
                body: Dict[str, Any] = {
                    "model": model,
                    "temperature": 0.0,
                    "max_tokens": 512,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": masked_src},
                    ],
                }
                if "gpt-oss" in model or "qwen" in model:
                    body["reasoning_effort"] = "low"
                resp = session.post(
                    f"{endpoint_base}/chat/completions",
                    headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                    json=body,
                    timeout=6,
                )

            if resp.status_code == 429:
                with self._lock:
                    self._cooldown_until = time.monotonic() + 30.0
                logger.info("Refuerzo IA (%s) en pausa 30 s por límite 429; continúa modo local.", prov)
                return None, 0, "Límite 429 alcanzado"

            if resp.status_code >= 400:
                err_detail = f"HTTP {resp.status_code}"
                try:
                    err_json = resp.json().get("error") or {}
                    msg = err_json.get("message") or ""
                    if msg:
                        err_detail = f"HTTP {resp.status_code}: {msg[:110]}"
                except Exception:
                    pass
                logger.debug("Refuerzo IA %s (%s)", err_detail, prov)
                return None, 0, err_detail

            data = resp.json()
            if prov == "gemini":
                cands = data.get("candidates") or []
                parts = (cands[0].get("content") or {}).get("parts") or [] if cands else []
                raw_out = "".join(p.get("text", "") for p in parts).strip()
            else:
                choices = data.get("choices") or []
                raw_out = (choices[0].get("message") or {}).get("content", "").strip() if choices else ""

            if not raw_out:
                return None, 0, "Respuesta vacía"

            refined = unmask_pii(raw_out, pii_map).strip()
            if not refined:
                return None, 0, "Respuesta vacía"
            if memory is not None:
                refined = memory.apply_learned_terms(cleaned, refined, src_lang, tgt_lang)

            elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
            return refined, elapsed_ms, ""
        except Exception as exc:
            logger.debug("Refuerzo IA falló (%s): %s", prov, exc)
            return None, 0, str(exc)[:110]

    def probe_provider(
        self,
        provider: str,
        cfg: Dict[str, Any],
        memory: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Manually test a single provider without cooldown, returning clear status without leaking keys."""
        prov = (provider or "groq").strip().lower()
        key, _, _ = self.resolve_provider_credentials(prov, cfg)
        if not key:
            return {
                "configured": False,
                "ok": False,
                "ms": 0,
                "sample": "",
                "error": "Sin configurar",
            }
        refined, ms, err = self._request_refinement(
            "Hello, how are you?",
            "en",
            "es",
            prov,
            cfg,
            domain="general",
            memory=memory,
        )
        if refined is not None:
            return {
                "configured": True,
                "ok": True,
                "ms": ms,
                "sample": refined,
                "error": "",
            }
        return {
            "configured": True,
            "ok": False,
            "ms": 0,
            "sample": "",
            "error": err or "No respondió",
        }

    def refine_translation(
        self,
        source_text: str,
        src_lang: str,
        tgt_lang: str,
        provider: str,
        cfg: Dict[str, Any],
        domain: str = "auto",
        recent_context: str = "",
        memory: Optional[Any] = None,
    ) -> Optional[Tuple[str, int]]:
        cleaned = (source_text or "").strip()
        if not cleaned or src_lang == tgt_lang:
            return None

        now = time.monotonic()
        with self._lock:
            if now < self._cooldown_until:
                return None

        prov = (provider or cfg.get("ai_boost_provider") or "groq").strip().lower()
        refined, elapsed_ms, _ = self._request_refinement(
            cleaned,
            src_lang,
            tgt_lang,
            prov,
            cfg,
            domain=domain,
            memory=memory,
        )
        if refined is None:
            return None
        return refined, elapsed_ms
