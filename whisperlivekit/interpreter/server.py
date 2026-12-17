"""FastAPI + WebSocket backend for the real-time bilingual interpreter."""

from __future__ import annotations

import asyncio
import json
import logging
from logging.handlers import RotatingFileHandler
import os
import sys
import threading
import time
import uuid
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Set

import numpy as np
from fastapi import Body, FastAPI, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, Response

from whisperlivekit.interpreter.ai_booster import AIBoosterEngine, should_ai_boost
from whisperlivekit.interpreter.audio_capture import AudioCaptureManager, list_audio_devices
from whisperlivekit.interpreter.domains import list_domains
from whisperlivekit.interpreter.engines import (
    ApiInterpreterEngine,
    GeminiInterpreterEngine,
    LocalInterpreterEngine,
)
from whisperlivekit.interpreter.memory import InterpreterMemory, detect_call_domain
from whisperlivekit.interpreter.model_pack import find_local_zipformer_dir
from whisperlivekit.interpreter.streaming_stt import BilingualZipformerEngine

logger = logging.getLogger(__name__)
APP_VERSION = "1.1.2"
_VERSION_CACHE: Dict[str, Any] = {"checked_at": 0.0, "payload": None}
_VERSION_CACHE_LOCK = threading.Lock()


def _parse_semver(tag: str) -> tuple[int, ...]:
    nums = [int(x) for x in __import__("re").findall(r"\d+", tag or "")]
    return tuple(nums[:3]) if nums else (0,)


def _is_newer_version(latest: str, current: str) -> bool:
    return _parse_semver(latest) > _parse_semver(current)

def _resolve_asset(filename: str) -> Path:
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        cand = Path(meipass) / "whisperlivekit" / "interpreter" / filename
        if cand.is_file():
            return cand
    return Path(__file__).parent / filename


_UI_PATH = _resolve_asset("ui.html")
_FAVICON_PATH = _resolve_asset("favicon.png")


def _mask_secret(val: str) -> str:
    s = (val or "").strip()
    if not s:
        return ""
    if len(s) >= 4:
        return f"••••{s[-4:]}"
    return "••••"


def _is_allowed_local_origin(origin: Optional[str]) -> bool:
    if not origin:
        return True
    low = origin.strip().lower()
    return (
        low.startswith("http://127.0.0.1")
        or low.startswith("http://localhost")
        or low.startswith("http://testserver")
    )


def default_config_path() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / ".cache"))
    return base / "WhisperLiveKit" / "config.json"


def default_log_path() -> Path:
    return default_config_path().parent / "interpreter.log"


def configure_interpreter_logging(log_path: Optional[Path] = None) -> Path:
    """Attach a rotating UTF-8 diagnostic log handler (idempotent, HIPAA-safe: no PHI)."""
    target = Path(log_path) if log_path is not None else default_log_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    root_logger = logging.getLogger()
    if root_logger.level == logging.NOTSET or root_logger.level > logging.INFO:
        root_logger.setLevel(logging.INFO)
    resolved = str(target.resolve())
    for h in root_logger.handlers:
        if isinstance(h, RotatingFileHandler) and getattr(h, "baseFilename", "") == resolved:
            return target
    handler = RotatingFileHandler(
        resolved,
        maxBytes=2 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    root_logger.addHandler(handler)
    return target


def _default_config() -> Dict[str, Any]:
    return {
        "engine_mode": "local_stream",  # "local_stream" | "gemini" | "api"
        "domain": "auto",             # "auto" (default) | "medical" | "nursing" | "emergency_911" | "legal" | "school" | "mental_health" | "insurance_finance" | "general"
        "local_translator": "opus",   # "opus" (fast EN<->ES int8) | "nllb" (int8 fallback)
        "audio_source": "system",     # "system" | "mic" | "both"
        "translation_enabled": True,  # True = subtitles + live bidirectional EN <-> ES translation
        "learning_enabled": True,     # True = anonymized 3-call auto-learning + cache
        "loopback_device_id": None,
        "mic_device_id": None,
        "silence_ms": 600,
        "ai_boost_enabled": False,
        "ai_boost_provider": "groq",  # "groq" | "gemini"
        "context_prompt": "",
        "en_label": "Proveedor (EN)",
        "es_label": "Cliente (ES)",
        "gemini_api_key": "",
        "gemini_model": "gemini-3.5-flash-lite",
        "api_base_url": "https://api.openai.com/v1",
        "api_key": "",
        "api_stt_model": "whisper-1",
        "api_translate_model": "gpt-4o-mini",
    }


class InterpreterController:
    """Coordinates audio capture, inference worker queue, and WebSocket broadcasts."""

    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        shutdown_event: threading.Event,
        memory_db_path: Optional[Path] = None,
    ) -> None:
        self.loop = loop
        self.shutdown_event = shutdown_event
        self.config = _default_config()
        self._config_lock = threading.Lock()
        self._config_path = (
            Path(memory_db_path).parent / "config.json"
            if memory_db_path is not None
            else default_config_path()
        )
        self._load_persisted_config()

        self._clients: Set[WebSocket] = set()
        self._clients_lock = asyncio.Lock()

        self.memory = InterpreterMemory(db_path=memory_db_path)
        self._local_engine = LocalInterpreterEngine()
        self._zipformer_engine = BilingualZipformerEngine(self._local_engine)
        self._ai_booster = AIBoosterEngine()
        self._gemini_engine = GeminiInterpreterEngine()
        self._api_engine = ApiInterpreterEngine()

        self._capture = AudioCaptureManager(
            on_utterance=self._on_utterance,
            on_level=self._on_level,
            on_error=self._on_audio_error,
            on_stream_chunk=self._on_stream_chunk,
            on_status=self._emit_status,
        )

        self._infer_cond = threading.Condition()
        self._stream_chunks: deque[tuple[str, np.ndarray, bool]] = deque(maxlen=400)
        self._pending_finals: list[tuple[str, np.ndarray]] = []
        self._pending_interims: Dict[str, np.ndarray] = {}
        self._active_turn_ids: Dict[str, str] = {}
        self._active_turn_prefix: Dict[str, tuple[str, str, str]] = {}
        self._last_final_turn: Dict[str, Dict[str, Any]] = {}
        self._recent_utterances: deque[str] = deque(maxlen=3)
        self._call_id = uuid.uuid4().hex[:12]
        self._worker_stop = False
        self._worker_thread = threading.Thread(
            target=self._inference_loop, name="wlk-interpreter-infer", daemon=True
        )
        self._worker_thread.start()

        self._trans_cond = threading.Condition()
        self._pending_trans_finals: deque[tuple] = deque(maxlen=4)
        self._pending_trans_partials: Dict[str, tuple] = {}
        self._trans_thread = threading.Thread(
            target=self._translation_loop, name="wlk-interpreter-trans", daemon=True
        )
        self._trans_thread.start()

        self._shutdown_timer: Optional[threading.Timer] = None
        self._shutdown_lock = threading.Lock()
        self.ever_connected = False
        self._session_active = False
        self._last_level_emit: Dict[str, float] = {}

    def cancel_scheduled_shutdown(self) -> None:
        with self._shutdown_lock:
            if self._shutdown_timer is not None:
                self._shutdown_timer.cancel()
                self._shutdown_timer = None

    def schedule_shutdown(self, delay_s: float = 3.0) -> None:
        self.stop_session(silent=True)
        with self._shutdown_lock:
            if self._shutdown_timer is not None:
                self._shutdown_timer.cancel()
            if delay_s <= 0:
                self.shutdown_event.set()
            else:
                self._shutdown_timer = threading.Timer(delay_s, self.shutdown_event.set)
                self._shutdown_timer.daemon = True
                self._shutdown_timer.start()

    def _broadcast_sync(self, payload: Dict[str, Any]) -> None:
        if self.loop.is_closed():
            return
        asyncio.run_coroutine_threadsafe(self._broadcast(payload), self.loop)

    async def _broadcast(self, payload: Dict[str, Any]) -> None:
        async with self._clients_lock:
            clients = list(self._clients)
        dead: list[WebSocket] = []
        for ws in clients:
            try:
                await ws.send_json(payload)
            except Exception:
                dead.append(ws)
        if dead:
            async with self._clients_lock:
                for ws in dead:
                    self._clients.discard(ws)

    def _emit_status(self, state: str, message: str) -> None:
        self._broadcast_sync({
            "type": "status",
            "state": state,
            "message": message,
            "running": self._session_active,
        })

    def _on_level(self, source_tag: str, level: float) -> None:
        now = time.monotonic()
        if (now - self._last_level_emit.get(source_tag, 0.0)) < 0.09:
            return
        self._last_level_emit[source_tag] = now
        self._broadcast_sync({
            "type": "level",
            "source": source_tag,
            "level": round(level, 3),
        })

    def _on_audio_error(self, message: str) -> None:
        self._session_active = False
        self._broadcast_sync({"type": "error", "message": message})
        self._emit_status("error", message)

    def _on_utterance(self, source_tag: str, audio: np.ndarray, is_final: bool) -> None:
        if not self._session_active:
            return
        with self._infer_cond:
            if is_final:
                while len(self._pending_finals) >= 3:
                    self._pending_finals.pop(0)
                self._pending_finals.append((source_tag, audio))
                self._pending_interims.pop(source_tag, None)
            else:
                self._pending_interims[source_tag] = audio
            self._infer_cond.notify()

    def _on_stream_chunk(self, source_tag: str, chunk: np.ndarray, is_turn_end: bool) -> None:
        if not self._session_active:
            return
        with self._infer_cond:
            self._stream_chunks.append((source_tag, chunk, is_turn_end))
            self._infer_cond.notify()

    def _merge_turn_payload(
        self,
        job_source: str,
        res: Any,
        is_stream: bool,
        is_final: bool,
    ) -> Dict[str, Any]:
        """Merge brief pauses from the same speaker/language into one continuous paragraph."""
        turn_id = self._active_turn_ids.get(job_source)
        prev = self._last_final_turn.get(job_source)
        now = time.monotonic()

        if not turn_id:
            if (
                is_stream
                and prev is not None
                and prev["lang"] == res.detected_lang
                and (now - prev["ended_at"]) <= 1.6
                and len(prev["original"]) < 150
                and not prev["original"].rstrip().endswith((".", "?", "!"))
            ):
                turn_id = prev["id"]
                self._active_turn_prefix[job_source] = (
                    prev["en_text"],
                    prev["es_text"],
                    prev["original"],
                )
            else:
                turn_id = uuid.uuid4().hex[:10]
                self._active_turn_prefix.pop(job_source, None)
            self._active_turn_ids[job_source] = turn_id
        elif job_source in self._active_turn_prefix and prev is not None and prev["lang"] != res.detected_lang:
            # Language flipped after an initial sub-second partial; split into a clean new turn.
            self._active_turn_prefix.pop(job_source, None)
            turn_id = uuid.uuid4().hex[:10]
            self._active_turn_ids[job_source] = turn_id

        prefix = self._active_turn_prefix.get(job_source)
        if prefix:
            en_text = f"{prefix[0]} {res.en_text}".strip() if (prefix[0] and res.en_text) else (res.en_text or prefix[0])
            es_text = f"{prefix[1]} {res.es_text}".strip() if (prefix[1] and res.es_text) else (res.es_text or prefix[1])
            orig_text = f"{prefix[2]} {res.original}".strip() if (prefix[2] and res.original) else (res.original or prefix[2])
        else:
            en_text = res.en_text
            es_text = res.es_text
            orig_text = res.original

        payload = {
            "type": "final" if is_final else "partial",
            "id": turn_id,
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "source": job_source,
            "speaker": self._speaker_for(job_source, res.detected_lang),
            "detected_lang": res.detected_lang,
            "en_text": en_text,
            "es_text": es_text,
            "stt_ms": res.stt_ms,
            "translate_ms": res.translate_ms,
        }

        if is_final:
            self._last_final_turn[job_source] = {
                "id": turn_id,
                "lang": res.detected_lang,
                "en_text": en_text,
                "es_text": es_text,
                "original": orig_text,
                "ended_at": now,
            }
            self._active_turn_ids.pop(job_source, None)
            self._active_turn_prefix.pop(job_source, None)

        return payload

    def _schedule_ai_boost(
        self,
        payload: Dict[str, Any],
        cfg: Dict[str, Any],
        active_domain: str,
        recent_context: str,
    ) -> None:
        src_lang = payload.get("detected_lang", "en")
        tgt_lang = "es" if src_lang == "en" else "en"
        orig_text = (payload.get("en_text") if src_lang == "en" else payload.get("es_text")) or ""
        local_trans = (payload.get("es_text") if src_lang == "en" else payload.get("en_text")) or ""
        if not should_ai_boost(orig_text, src_lang, tgt_lang, memory=self.memory):
            return

        def _worker() -> None:
            res = self._ai_booster.refine_translation(
                orig_text,
                src_lang,
                tgt_lang,
                provider=cfg.get("ai_boost_provider", "groq"),
                cfg=cfg,
                domain=active_domain,
                recent_context=recent_context,
                memory=self.memory,
            )
            if res is None or not self._session_active:
                return
            refined, boost_ms = res
            if refined.strip().lower() == local_trans.strip().lower():
                return

            en_out = orig_text if src_lang == "en" else refined
            es_out = orig_text if src_lang == "es" else refined
            src_tag = payload.get("source", "call")
            turn_id = payload["id"]

            prev = self._last_final_turn.get(src_tag)
            if prev is not None and prev.get("id") == turn_id:
                prev["en_text"] = en_out
                prev["es_text"] = es_out

            self._broadcast_sync({
                "type": "boost",
                "id": turn_id,
                "detected_lang": src_lang,
                "en_text": en_out,
                "es_text": es_out,
                "boosted": True,
                "boost_ms": boost_ms,
            })

        threading.Thread(target=_worker, name="wlk-ai-boost", daemon=True).start()

    def _translation_loop(self) -> None:
        while not self._worker_stop:
            job = None
            with self._trans_cond:
                while (
                    not self._worker_stop
                    and not self._pending_trans_finals
                    and not self._pending_trans_partials
                ):
                    self._trans_cond.wait(timeout=0.5)
                if self._worker_stop:
                    break
                if self._pending_trans_finals:
                    job = self._pending_trans_finals.popleft()
                elif self._pending_trans_partials:
                    key = next(iter(self._pending_trans_partials))
                    job = self._pending_trans_partials.pop(key)

            if job is None or not self._session_active:
                continue

            turn_id, job_source, src_lang, orig_full, is_final, cfg, active_domain, recent_context = job
            if not orig_full:
                continue

            try:
                translated, tr_ms = self._zipformer_engine.translate_incremental(
                    turn_id,
                    orig_full,
                    src_lang,
                    is_final=is_final,
                    local_translator=cfg.get("local_translator", "opus"),
                    memory=self.memory,
                )
            except Exception:
                logger.debug("Error en hilo de traducción streaming", exc_info=True)
                continue

            if not translated or not self._session_active:
                continue

            en_out = orig_full if src_lang == "en" else translated
            es_out = orig_full if src_lang == "es" else translated

            if is_final:
                prev = self._last_final_turn.get(job_source)
                if prev is not None and prev.get("id") == turn_id:
                    prev["en_text"] = en_out
                    prev["es_text"] = es_out

            self._broadcast_sync({
                "type": "trans_update",
                "id": turn_id,
                "detected_lang": src_lang,
                "en_text": en_out,
                "es_text": es_out,
                "translate_ms": tr_ms,
                "is_final": is_final,
            })

            if is_final and cfg.get("ai_boost_enabled", False):
                self._schedule_ai_boost(
                    {
                        "id": turn_id,
                        "source": job_source,
                        "detected_lang": src_lang,
                        "en_text": en_out,
                        "es_text": es_out,
                    },
                    cfg,
                    active_domain,
                    recent_context,
                )

    def _speaker_for(self, source_tag: str, detected_lang: str) -> str:
        # When capturing both channels, channel identity confirms speaker role,
        # while language still selects EN vs ES label clearly.
        en_label = (self.config.get("en_label") or "Proveedor (EN)").strip()
        es_label = (self.config.get("es_label") or "Cliente (ES)").strip()
        base = en_label if detected_lang == "en" else es_label
        if self.config.get("audio_source") == "both":
            tag = "Llamada" if source_tag == "call" else "Mic"
            return f"{base} · {tag}"
        return base

    def _inference_loop(self) -> None:
        while not self._worker_stop:
            job_source: Optional[str] = None
            job_audio: Optional[np.ndarray] = None
            is_final = False
            is_stream = False

            with self._infer_cond:
                while (
                    not self._worker_stop
                    and not self._stream_chunks
                    and not self._pending_finals
                    and not self._pending_interims
                ):
                    self._infer_cond.wait(timeout=0.5)
                if self._worker_stop:
                    break
                if self._stream_chunks:
                    job_source, first_chunk, turn_end = self._stream_chunks.popleft()
                    pieces = [first_chunk]
                    while (
                        not turn_end
                        and self._stream_chunks
                        and self._stream_chunks[0][0] == job_source
                    ):
                        _, nxt_chunk, nxt_end = self._stream_chunks.popleft()
                        if len(nxt_chunk) > 0:
                            pieces.append(nxt_chunk)
                        if nxt_end:
                            turn_end = True
                            break
                    non_empty = [p for p in pieces if len(p) > 0]
                    job_audio = (
                        np.concatenate(non_empty)
                        if len(non_empty) > 1
                        else (non_empty[0] if non_empty else np.zeros(0, dtype=np.float32))
                    )
                    is_final = turn_end
                    is_stream = True
                elif self._pending_finals:
                    job_source, job_audio = self._pending_finals.pop(0)
                    is_final = True
                elif self._pending_interims:
                    job_source, job_audio = next(iter(self._pending_interims.items()))
                    self._pending_interims.pop(job_source, None)
                    is_final = False

            if job_audio is None or job_source is None or not self._session_active:
                continue

            try:
                cfg = dict(self.config)
                mode = cfg.get("engine_mode", "local_stream")
                translate_on = bool(cfg.get("translation_enabled", True))
                context_prompt = cfg.get("context_prompt", "")
                domain = cfg.get("domain", "auto")
                recent_list = list(self._recent_utterances)
                active_domain = detect_call_domain(recent_list) if domain == "auto" else domain
                recent_context = " ".join(recent_list)
                if is_stream:
                    res = self._zipformer_engine.process_chunk(
                        job_source,
                        job_audio,
                        is_turn_end=is_final,
                        translate=False,
                        local_translator=cfg.get("local_translator", "opus"),
                        memory=self.memory,
                        status_cb=lambda msg: self._emit_status("loading", msg),
                        context_prompt=context_prompt,
                        domain=active_domain,
                    )
                elif mode == "gemini":
                    res = self._gemini_engine.process(
                        job_audio,
                        api_key=cfg.get("gemini_api_key", ""),
                        model=cfg.get("gemini_model", "gemini-2.5-flash"),
                        translate=translate_on,
                        context_prompt=context_prompt,
                        domain=active_domain,
                        recent_context=recent_context,
                        memory=self.memory,
                    )
                elif mode == "api":
                    res = self._api_engine.process(
                        job_audio,
                        base_url=cfg.get("api_base_url", "https://api.openai.com/v1"),
                        api_key=cfg.get("api_key", ""),
                        stt_model=cfg.get("api_stt_model", "whisper-1"),
                        translate_model=cfg.get("api_translate_model", "gpt-4o-mini"),
                        translate=translate_on,
                        context_prompt=context_prompt,
                        domain=active_domain,
                        recent_context=recent_context,
                        memory=self.memory,
                    )
                else:
                    res = None
            except Exception as exc:
                logger.exception("Error en inferencia")
                self._broadcast_sync({"type": "error", "message": str(exc)})
                if is_final:
                    self._active_turn_ids.pop(job_source, None)
                    self._active_turn_prefix.pop(job_source, None)
                continue

            if res is None or not self._session_active:
                if is_final:
                    self._active_turn_ids.pop(job_source, None)
                    self._active_turn_prefix.pop(job_source, None)
                continue

            payload = self._merge_turn_payload(job_source, res, is_stream=is_stream, is_final=is_final)
            self._broadcast_sync(payload)

            if is_stream and translate_on and res.original:
                orig_full = (payload["en_text"] if res.detected_lang == "en" else payload["es_text"]).strip()
                t_job = (
                    payload["id"],
                    job_source,
                    res.detected_lang,
                    orig_full,
                    is_final,
                    cfg,
                    active_domain,
                    recent_context,
                )
                with self._trans_cond:
                    if is_final:
                        self._pending_trans_finals.append(t_job)
                        self._pending_trans_partials.pop(job_source, None)
                    else:
                        self._pending_trans_partials[job_source] = t_job
                    self._trans_cond.notify()

            if is_final:
                if (not is_stream) and translate_on and cfg.get("ai_boost_enabled", False):
                    self._schedule_ai_boost(payload, cfg, active_domain, recent_context)
                if res.original:
                    self._recent_utterances.append(res.original)
                    if cfg.get("learning_enabled", True):
                        try:
                            self.memory.observe_utterance(
                                self._call_id,
                                res.original,
                                res.detected_lang,
                                active_domain,
                            )
                        except Exception:
                            logger.debug("No se pudo registrar vocabulario automático", exc_info=True)

    @staticmethod
    def _normalize_config_value(key: str, val: Any) -> Any:
        if key == "engine_mode" and val == "local":
            return "local_stream"
        if key == "gemini_model" and val in ("gemini-2.5-flash", "gemini-2.0-flash"):
            return "gemini-3.5-flash-lite"
        if key == "api_translate_model" and val == "llama-3.1-8b-instant":
            return "openai/gpt-oss-20b"
        return val

    def _reconcile_provider_models(self) -> None:
        key = str(self.config.get("api_key") or "").strip()
        base_url = str(self.config.get("api_base_url") or "").strip().rstrip("/")
        if key.startswith("gsk_") and (not base_url or "openai.com" in base_url.lower()):
            base_url = "https://api.groq.com/openai/v1"
            self.config["api_base_url"] = base_url
        if "groq.com" in base_url.lower():
            stt = str(self.config.get("api_stt_model") or "").strip()
            tr = str(self.config.get("api_translate_model") or "").strip()
            if not stt or stt == "whisper-1":
                self.config["api_stt_model"] = "whisper-large-v3-turbo"
            if not tr or tr == "llama-3.1-8b-instant" or tr.startswith(("gpt-4", "gpt-3.5", "o1", "o3")):
                self.config["api_translate_model"] = "openai/gpt-oss-20b"

    def _load_persisted_config(self) -> None:
        if not self._config_path.is_file():
            return
        try:
            data = json.loads(self._config_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                for k, v in data.items():
                    if k in self.config:
                        self.config[k] = self._normalize_config_value(k, v)
                self._reconcile_provider_models()
        except Exception:
            logger.debug("No se pudo leer config persistente en %s", self._config_path, exc_info=True)

    def _save_persisted_config(self) -> None:
        with self._config_lock:
            try:
                self._config_path.parent.mkdir(parents=True, exist_ok=True)
                self._config_path.write_text(
                    json.dumps(self.config, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            except Exception:
                logger.debug("No se pudo guardar config en %s", self._config_path, exc_info=True)

    def update_config(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        if updates.get("clear_gemini_key"):
            self.config["gemini_api_key"] = ""
        if updates.get("clear_api_key"):
            self.config["api_key"] = ""

        for k, v in updates.items():
            if k not in self.config:
                continue
            if k in ("gemini_api_key", "api_key"):
                raw = str(v or "").strip()
                if not raw:
                    continue
                self.config[k] = raw
                continue
            self.config[k] = self._normalize_config_value(k, v)
        self._reconcile_provider_models()
        self._save_persisted_config()
        if self._capture.is_running:
            self._capture.update_silence_ms(int(self.config.get("silence_ms", 800)))
        return self.public_config()

    def public_config(self) -> Dict[str, Any]:
        cfg = dict(self.config)
        api_key_raw = cfg.get("api_key", "").strip()
        gem_key_raw = cfg.get("gemini_api_key", "").strip()
        cfg["has_api_key"] = bool(api_key_raw)
        cfg["has_gemini_key"] = bool(gem_key_raw)
        cfg["api_key_masked"] = _mask_secret(api_key_raw)
        cfg["gemini_key_masked"] = _mask_secret(gem_key_raw)
        cfg["api_key"] = ""
        cfg["gemini_api_key"] = ""
        return cfg

    def start_session(self) -> None:
        self.stop_session(silent=True)

        def _starter() -> None:
            try:
                mode = self.config.get("engine_mode", "local_stream")
                if mode == "local":
                    mode = "local_stream"
                if mode == "local_stream":
                    models_ready = (
                        find_local_zipformer_dir("en") is not None
                        and find_local_zipformer_dir("es") is not None
                    )
                    self._emit_status(
                        "loading",
                        "Cargando motores de voz y traducción en memoria..."
                        if models_ready
                        else "Preparando motores de voz y traducción (primera descarga)...",
                    )
                    self._zipformer_engine.ensure_loaded(
                        need_translation=bool(self.config.get("translation_enabled", True)),
                        local_translator=self.config.get("local_translator", "opus"),
                        status_cb=lambda msg: self._emit_status("loading", msg),
                    )
                elif mode == "gemini":
                    if not (self.config.get("gemini_api_key") or "").strip():
                        raise RuntimeError("Ingresa tu Gemini API Key en Configuración o usa el modo Local (Gratis).")
                else:
                    if not (self.config.get("api_key") or "").strip():
                        raise RuntimeError("Ingresa una API Key en Configuración o usa el modo Local (Gratis).")

                with self._infer_cond:
                    self._stream_chunks.clear()
                    self._pending_finals.clear()
                    self._pending_interims.clear()
                    self._active_turn_ids.clear()
                    self._active_turn_prefix.clear()
                    self._last_final_turn.clear()
                    self._recent_utterances.clear()
                    self._call_id = uuid.uuid4().hex[:12]
                with self._trans_cond:
                    self._pending_trans_finals.clear()
                    self._pending_trans_partials.clear()
                self._zipformer_engine.reset_all()

                self._capture.start(
                    source_mode=self.config.get("audio_source", "system"),
                    loopback_id=self.config.get("loopback_device_id"),
                    mic_id=self.config.get("mic_device_id"),
                    silence_ms=int(self.config.get("silence_ms", 800)),
                    stream_mode=(mode == "local_stream"),
                )
                self._session_active = True
                logger.info(
                    "Sesión iniciada | mode=%s audio=%s domain=%s silence_ms=%s ai_boost=%s",
                    mode,
                    self.config.get("audio_source", "system"),
                    self.config.get("domain", "auto"),
                    self.config.get("silence_ms", 800),
                    bool(self.config.get("ai_boost_enabled", False)),
                )
                self._emit_status("listening", "Escuchando conversación en tiempo real...")
            except Exception as exc:
                logger.exception("No se pudo iniciar la sesión")
                self._session_active = False
                self._broadcast_sync({"type": "error", "message": str(exc)})
                self._emit_status("idle", "Detenido")

        threading.Thread(target=_starter, name="wlk-interpreter-start", daemon=True).start()

    def stop_session(self, silent: bool = False) -> None:
        was_active = self._session_active
        self._session_active = False
        self._capture.stop()
        if was_active:
            logger.info("Sesión detenida")
        with self._infer_cond:
            self._stream_chunks.clear()
            self._pending_finals.clear()
            self._pending_interims.clear()
            self._active_turn_ids.clear()
            self._active_turn_prefix.clear()
            self._last_final_turn.clear()
            self._recent_utterances.clear()
        with self._trans_cond:
            self._pending_trans_finals.clear()
            self._pending_trans_partials.clear()
        self._zipformer_engine.reset_all()
        if not silent:
            self._emit_status("idle", "Detenido")

    def close(self) -> None:
        self.cancel_scheduled_shutdown()
        self.stop_session(silent=True)
        self._worker_stop = True
        with self._infer_cond:
            self._infer_cond.notify_all()
        with self._trans_cond:
            self._trans_cond.notify_all()
        self._ai_booster.close()
        self._gemini_engine.close()
        self._api_engine.close()
        self.memory.close()


def create_app(
    shutdown_event: Optional[threading.Event] = None,
    memory_db_path: Optional[Path] = None,
) -> FastAPI:
    """Create the FastAPI application for the bilingual interpreter UI and backend."""
    configure_interpreter_logging(
        Path(memory_db_path).parent / "interpreter.log" if memory_db_path is not None else None
    )
    evt = shutdown_event or threading.Event()
    app = FastAPI(title="WhisperLiveKit Intérprete EN <-> ES")
    app.state.shutdown_event = evt
    app.state.controller = None

    @app.middleware("http")
    async def _local_origin_guard(request: Request, call_next):
        if request.method not in ("GET", "HEAD", "OPTIONS"):
            origin = request.headers.get("origin")
            if not _is_allowed_local_origin(origin):
                return JSONResponse({"error": "Origen no autorizado"}, status_code=403)
        return await call_next(request)

    @app.on_event("startup")
    async def _on_startup() -> None:
        loop = asyncio.get_running_loop()
        app.state.controller = InterpreterController(loop, evt, memory_db_path=memory_db_path)

    @app.on_event("shutdown")
    async def _on_shutdown() -> None:
        ctrl: Optional[InterpreterController] = app.state.controller
        if ctrl is not None:
            ctrl.close()

    @app.get("/")
    async def index() -> HTMLResponse:
        return HTMLResponse(_UI_PATH.read_text(encoding="utf-8"))

    @app.get("/favicon.png")
    @app.get("/favicon.ico")
    async def favicon() -> Response:
        if _FAVICON_PATH.is_file():
            return Response(content=_FAVICON_PATH.read_bytes(), media_type="image/png")
        return Response(status_code=404)

    @app.get("/api/health")
    async def health() -> JSONResponse:
        return JSONResponse({"status": "ok"})

    @app.get("/api/logs")
    async def get_logs(lines: int = Query(default=120, ge=10, le=400)) -> JSONResponse:
        path = (
            Path(memory_db_path).parent / "interpreter.log"
            if memory_db_path is not None
            else default_log_path()
        )
        if not path.is_file():
            return JSONResponse({"path": str(path), "lines": []})
        content = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return JSONResponse({"path": str(path), "lines": content[-lines:]})

    @app.get("/api/domains")
    async def domains() -> JSONResponse:
        return JSONResponse({"domains": list_domains()})

    @app.get("/api/devices")
    async def devices() -> JSONResponse:
        try:
            data = await asyncio.to_thread(list_audio_devices)
            return JSONResponse(data)
        except Exception as exc:
            return JSONResponse({"error": str(exc), "loopback": [], "microphones": []}, status_code=500)

    @app.get("/api/config")
    async def get_config() -> JSONResponse:
        ctrl: InterpreterController = app.state.controller
        return JSONResponse(ctrl.public_config())

    @app.post("/api/config")
    async def save_config(payload: Dict[str, Any] = Body(...)) -> JSONResponse:
        ctrl: InterpreterController = app.state.controller
        updated = ctrl.update_config(payload)
        return JSONResponse({"ok": True, "config": updated})

    @app.post("/api/test_boost")
    async def test_boost_apis(payload: Optional[Dict[str, Any]] = Body(default=None)) -> JSONResponse:
        ctrl: InterpreterController = app.state.controller
        if isinstance(payload, dict) and payload:
            ctrl.update_config(payload)
        cfg = dict(ctrl.config)

        def _run_tests() -> Dict[str, Any]:
            with ctrl._ai_booster._lock:
                ctrl._ai_booster._cooldown_until = 0.0
            return {
                prov: ctrl._ai_booster.probe_provider(prov, cfg, memory=ctrl.memory)
                for prov in ("gemini", "groq")
            }

        out = await asyncio.to_thread(_run_tests)
        return JSONResponse(out)

    @app.get("/api/memory")
    async def get_memory() -> JSONResponse:
        ctrl: InterpreterController = app.state.controller
        return JSONResponse(ctrl.memory.get_summary())

    @app.post("/api/memory/approve")
    async def approve_memory_phrase(payload: Dict[str, Any] = Body(...)) -> JSONResponse:
        ctrl: InterpreterController = app.state.controller
        try:
            pid = ctrl.memory.approve_phrase(
                source_text=payload.get("source_text", ""),
                target_text=payload.get("target_text", ""),
                src_lang=payload.get("src_lang", "en"),
                tgt_lang=payload.get("tgt_lang", "es"),
                domain=payload.get("domain", "auto"),
            )
            return JSONResponse({"ok": True, "id": pid, "summary": ctrl.memory.get_summary()})
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    @app.post("/api/memory/flag")
    async def flag_memory_phrase(payload: Dict[str, Any] = Body(...)) -> JSONResponse:
        ctrl: InterpreterController = app.state.controller
        try:
            fid = ctrl.memory.flag_pending(
                source_text=payload.get("source_text", ""),
                suggested_target=payload.get("suggested_target", ""),
                src_lang=payload.get("src_lang", "en"),
                tgt_lang=payload.get("tgt_lang", "es"),
                domain=payload.get("domain", "auto"),
            )
            return JSONResponse({"ok": True, "id": fid, "summary": ctrl.memory.get_summary()})
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    @app.post("/api/memory/term")
    async def add_memory_term(payload: Dict[str, Any] = Body(...)) -> JSONResponse:
        ctrl: InterpreterController = app.state.controller
        try:
            tid = ctrl.memory.add_term(
                source_term=payload.get("source_term", ""),
                target_term=payload.get("target_term", ""),
                src_lang=payload.get("src_lang", "en"),
                tgt_lang=payload.get("tgt_lang", "es"),
                domain=payload.get("domain", "auto"),
            )
            return JSONResponse({"ok": True, "id": tid, "summary": ctrl.memory.get_summary()})
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    @app.post("/api/memory/resolve")
    async def resolve_memory_pending(payload: Dict[str, Any] = Body(...)) -> JSONResponse:
        ctrl: InterpreterController = app.state.controller
        ctrl.memory.resolve_pending(
            pending_id=int(payload["id"]),
            mode=payload.get("mode", "phrase"),
            source_text=payload.get("source_text"),
            target_text=payload.get("target_text"),
        )
        return JSONResponse({"ok": True, "summary": ctrl.memory.get_summary()})

    @app.delete("/api/memory/phrase/{phrase_id}")
    async def delete_memory_phrase(phrase_id: int) -> JSONResponse:
        ctrl: InterpreterController = app.state.controller
        ctrl.memory.delete_phrase(phrase_id)
        return JSONResponse({"ok": True, "summary": ctrl.memory.get_summary()})

    @app.delete("/api/memory/term/{term_id}")
    async def delete_memory_term(term_id: int) -> JSONResponse:
        ctrl: InterpreterController = app.state.controller
        ctrl.memory.delete_term(term_id)
        return JSONResponse({"ok": True, "summary": ctrl.memory.get_summary()})

    @app.post("/api/memory/clear")
    async def clear_memory() -> JSONResponse:
        ctrl: InterpreterController = app.state.controller
        ctrl.memory.clear_all()
        return JSONResponse({"ok": True, "summary": ctrl.memory.get_summary()})

    @app.post("/api/memory/seed")
    async def seed_memory() -> JSONResponse:
        ctrl: InterpreterController = app.state.controller
        added = ctrl.memory.seed_builtin_knowledge(force=True)
        return JSONResponse({"ok": True, "added": added, "summary": ctrl.memory.get_summary()})

    @app.get("/api/memory/export")
    async def export_memory(format: str = Query(default="json")) -> Response:
        ctrl: InterpreterController = app.state.controller
        fmt = (format or "json").strip().lower()
        if fmt == "csv":
            csv_data = "\ufeff" + ctrl.memory.export_csv()
            return Response(
                content=csv_data.encode("utf-8"),
                media_type="text/csv; charset=utf-8",
                headers={"Content-Disposition": 'attachment; filename="interpret_atease_memory.csv"'},
            )
        bundle = ctrl.memory.export_bundle()
        return Response(
            content=json.dumps(bundle, ensure_ascii=False, indent=2).encode("utf-8"),
            media_type="application/json; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="interpret_atease_memory.json"'},
        )

    @app.post("/api/memory/import")
    async def import_memory(payload: Dict[str, Any] = Body(...)) -> JSONResponse:
        ctrl: InterpreterController = app.state.controller
        try:
            if isinstance(payload.get("csv"), str):
                counts = ctrl.memory.import_csv(payload["csv"])
            else:
                counts = ctrl.memory.import_bundle(payload)
            return JSONResponse({"ok": True, "imported": counts, "summary": ctrl.memory.get_summary()})
        except Exception as exc:
            return JSONResponse({"error": f"No se pudo importar el archivo: {exc}"}, status_code=400)

    @app.get("/api/version")
    async def check_version() -> JSONResponse:
        now = time.monotonic()
        with _VERSION_CACHE_LOCK:
            cached = _VERSION_CACHE.get("payload")
            if cached is not None and (now - _VERSION_CACHE.get("checked_at", 0.0)) < 21600.0:
                return JSONResponse(cached)

        def _fetch_latest() -> Dict[str, Any]:
            result = {
                "current": APP_VERSION,
                "latest": APP_VERSION,
                "update_available": False,
                "release_url": "https://interpretatease.vercel.app/#descargas",
            }
            try:
                import requests

                resp = requests.get(
                    "https://api.github.com/repos/adandavid98/Interpret-AtEase/releases/latest",
                    headers={"Accept": "application/vnd.github+json"},
                    timeout=3,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    latest_tag = str(data.get("tag_name") or "").strip()
                    if latest_tag:
                        result["latest"] = latest_tag
                        result["update_available"] = _is_newer_version(latest_tag, APP_VERSION)
            except Exception:
                pass
            return result

        payload = await asyncio.to_thread(_fetch_latest)
        with _VERSION_CACHE_LOCK:
            _VERSION_CACHE["checked_at"] = time.monotonic()
            _VERSION_CACHE["payload"] = payload
        return JSONResponse(payload)

    @app.post("/api/boost")
    async def manual_boost(payload: Dict[str, Any] = Body(...)) -> JSONResponse:
        ctrl: InterpreterController = app.state.controller
        cfg = dict(ctrl.config)
        provider = cfg.get("ai_boost_provider", "groq")
        err = AIBoosterEngine.missing_key_error(provider, cfg)
        if err:
            return JSONResponse({"error": err}, status_code=400)

        source_text = (payload.get("source_text") or "").strip()
        src_lang = payload.get("src_lang", "en")
        tgt_lang = payload.get("tgt_lang") or ("es" if src_lang == "en" else "en")
        domain = payload.get("domain") or cfg.get("domain", "auto")
        if not source_text:
            return JSONResponse({"error": "No hay texto para pulir."}, status_code=400)

        res = await asyncio.to_thread(
            ctrl._ai_booster.refine_translation,
            source_text,
            src_lang,
            tgt_lang,
            provider,
            cfg,
            domain,
            " ".join(ctrl._recent_utterances),
            ctrl.memory,
        )
        if res is None:
            return JSONResponse(
                {"error": "No se pudo consultar la IA en este momento (límite o conexión)."},
                status_code=503,
            )
        refined, boost_ms = res
        turn_id = payload.get("id")
        if turn_id:
            for src_tag, prev in ctrl._last_final_turn.items():
                if prev.get("id") == turn_id:
                    if src_lang == "en":
                        prev["es_text"] = refined
                    else:
                        prev["en_text"] = refined
        return JSONResponse({"ok": True, "translation": refined, "boost_ms": boost_ms})

    @app.post("/api/translate")
    async def translate_edited(payload: Dict[str, Any] = Body(...)) -> JSONResponse:
        ctrl: InterpreterController = app.state.controller
        text = (payload.get("text") or "").strip()
        if not text:
            return JSONResponse({"error": "El texto a traducir no puede estar vacío."}, status_code=400)
        src_lang = "es" if payload.get("src_lang") == "es" else "en"
        tgt_lang = payload.get("tgt_lang") or ("es" if src_lang == "en" else "en")
        cfg = dict(ctrl.config)

        cached = ctrl.memory.lookup_exact_phrase(text, src_lang, tgt_lang)
        if cached is not None:
            translated = cached
            translate_ms = 0
        else:
            t0 = time.perf_counter()
            try:
                translated = await asyncio.to_thread(
                    ctrl._local_engine.translate_clause,
                    text,
                    src_lang,
                    tgt_lang,
                    True,
                    cfg.get("local_translator", "opus"),
                )
            except Exception as exc:
                return JSONResponse(
                    {"error": f"No se pudo re-traducir localmente: {exc}"},
                    status_code=503,
                )
            translated = ctrl.memory.apply_learned_terms(text, translated, src_lang, tgt_lang)
            translate_ms = int(round((time.perf_counter() - t0) * 1000))

        turn_id = payload.get("id")
        if turn_id:
            for prev in ctrl._last_final_turn.values():
                if prev.get("id") == turn_id:
                    prev["original"] = text
                    if src_lang == "en":
                        prev["en_text"] = text
                        prev["es_text"] = translated
                    else:
                        prev["es_text"] = text
                        prev["en_text"] = translated

        return JSONResponse({"ok": True, "translation": translated, "translate_ms": translate_ms})

    @app.post("/api/shutdown")
    async def shutdown(immediate: bool = Query(default=False)) -> JSONResponse:
        ctrl: Optional[InterpreterController] = app.state.controller
        if ctrl is not None:
            ctrl.schedule_shutdown(delay_s=0.0 if immediate else 3.0)
        else:
            evt.set()
        return JSONResponse({"shutting_down": True})

    @app.websocket("/ws")
    async def ws_endpoint(websocket: WebSocket) -> None:
        if not _is_allowed_local_origin(websocket.headers.get("origin")):
            await websocket.close(code=1008)
            return
        ctrl: InterpreterController = app.state.controller
        ctrl.ever_connected = True
        ctrl.cancel_scheduled_shutdown()
        await websocket.accept()
        async with ctrl._clients_lock:
            ctrl._clients.add(websocket)

        await websocket.send_json({
            "type": "status",
            "state": "listening" if ctrl._session_active else "idle",
            "message": "Escuchando conversación en tiempo real..." if ctrl._session_active else "Listo para iniciar",
            "running": ctrl._session_active,
        })

        try:
            while True:
                msg = await websocket.receive_json()
                action = msg.get("action")
                if action == "update_config":
                    cfg = msg.get("config") or {}
                    ctrl.update_config(cfg)
                    await websocket.send_json({"type": "config_updated", "config": ctrl.public_config()})
                elif action == "start":
                    if "config" in msg and isinstance(msg["config"], dict):
                        ctrl.update_config(msg["config"])
                    ctrl.start_session()
                elif action == "stop":
                    ctrl.stop_session()
        except WebSocketDisconnect:
            pass
        finally:
            remaining = 0
            async with ctrl._clients_lock:
                ctrl._clients.discard(websocket)
                remaining = len(ctrl._clients)
            if remaining == 0:
                ctrl.schedule_shutdown(delay_s=3.5)

    return app
