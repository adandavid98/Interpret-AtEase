"""Lightweight local adaptive memory (SQLite + FTS5) with HIPAA-conscious privacy filters."""

from __future__ import annotations

import csv
import io
import logging
import os
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

_MAX_AUTO_VOCAB = 10000
_MIN_CALLS_FOR_AUTO_VOCAB = 3

_STOPWORDS = frozenset({
    "about", "after", "again", "also", "always", "another", "because", "before", "being",
    "between", "could", "doing", "during", "every", "first", "going", "great", "having",
    "hello", "inside", "maybe", "might", "never", "other", "please", "really", "right",
    "should", "since", "something", "still", "thank", "thanks", "their", "there", "these",
    "thing", "think", "those", "three", "through", "today", "tomorrow", "under", "until",
    "using", "where", "which", "while", "would", "yesterday", "yours",
    "ahora", "algo", "alguien", "antes", "aqui", "buenas", "bueno", "buenos", "claro",
    "como", "conmigo", "contigo", "cuando", "decir", "desde", "despues", "donde", "entonces",
    "entre", "estaba", "estan", "estar", "estas", "estoy", "favor", "gracias", "hacer",
    "hasta", "holaa", "luego", "manana", "mejor", "menos", "mientras", "mismo", "muchas",
    "mucho", "necesito", "ningun", "nuestra", "nuestro", "nunca", "otros", "parece", "puede",
    "puedo", "quiere", "quiero", "salud", "seguro", "siempre", "sobre", "tengo", "tiempo",
    "tiene", "tienen", "todas", "todos", "trabajo", "usted", "vamos", "viene", "tardes",
})

_DOMAIN_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "emergency_911": (
        "911", "emergency", "ambulance", "paramedics", "police", "fire department", "cpr",
        "cross street", "unconscious", "not breathing", "bleeding heavily", "overdose",
        "emergencia", "ambulancia", "policia", "bomberos", "inconsciente", "no respira",
    ),
    "legal": (
        "your honor", "court", "hearing", "arraignment", "bail", "bond", "defendant", "plaintiff",
        "prosecutor", "public defender", "plea", "guilty", "not guilty", "probation", "subpoena",
        "restraining order", "warrant", "su senoria", "audiencia", "fianza", "acusado", "fiscal",
        "defensor publico", "orden de restriccion",
    ),
    "mental_health": (
        "mandated reporter", "suicidal ideation", "safety plan", "panic attack", "flashback",
        "hypervigilance", "dissociation", "anhedonia", "grounding technique", "cognitive distortion",
        "psychotropic", "therapist", "counseling", "behavioral health", "ptsd", "phq-9",
        "terapeuta", "salud mental", "ataque de panico", "pensamientos suicidas", "plan de seguridad",
        "informante obligatorio",
    ),
    "insurance_finance": (
        "deductible", "co-pay", "copay", "out-of-pocket maximum", "in-network", "out of network",
        "policyholder", "claims adjuster", "recorded statement", "bodily injury", "liability insurance",
        "comprehensive coverage", "collision coverage", "total loss", "salvage value", "tow yard",
        "underwriter", "checking account", "savings account", "overdraft", "insufficient funds",
        "paystub", "proof of income", "workers compensation", "deducible", "copago", "poliza",
        "declaracion grabada", "ajustador", "comprobante de ingresos", "estado de cuenta",
    ),
    "school": (
        "iep", "504 plan", "counselor", "principal", "attendance", "truancy", "esl", "eld",
        "special education", "speech therapy", "report card", "parent-teacher", "enrollment",
        "consejero escolar", "educacion especial", "terapia del habla", "boleta", "escuela",
    ),
    "nursing": (
        "vital signs", "wound care", "dressing change", "oxygen saturation", "home health",
        "physical therapy", "discharge instructions", "caregiver", "blood sugar", "insulin",
        "enfermera", "signos vitales", "curacion", "herida", "terapia fisica", "alta medica",
    ),
    "medical": (
        "appointment", "doctor", "clinic", "patient", "copay", "insurance", "prescription",
        "dosage", "refill", "pharmacy", "allergies", "symptoms", "mri", "ct scan", "ultrasound",
        "biopsy", "colonoscopy", "endoscopy", "ekg", "blood pressure", "fever", "pain", "lab work",
        "cita medica", "receta", "dosis", "farmacia", "alergias", "sintomas", "resonancia", "tomografia",
    ),
}

_DATE_RE = re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b")
_PHONE_RE = re.compile(r"(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]?\d{3}[-.\s]?\d{4}")
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_CURRENCY_RE = re.compile(r"\$\d+(?:[.,]\d{1,2})?")
_LONG_NUM_RE = re.compile(r"\b\d{3,}(?:[-/]\d+)*\b")


def default_memory_db_path() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / ".cache"))
    return base / "WhisperLiveKit" / "interpreter_memory.db"


def _normalize_phrase(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", (text or "").strip().lower())
    return cleaned.strip(".,!?;:\"'¡¿ ")


def _anonymize_text(text: str) -> str:
    """Strip dates, phone numbers, emails, currency, and multi-digit IDs before vocab extraction."""
    out = _EMAIL_RE.sub(" ", text or "")
    out = _PHONE_RE.sub(" ", out)
    out = _DATE_RE.sub(" ", out)
    out = _CURRENCY_RE.sub(" ", out)
    out = _LONG_NUM_RE.sub(" ", out)
    return out


def _strip_accents_basic(text: str) -> str:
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


def detect_call_domain(recent_texts: List[str]) -> str:
    """Infer call domain from recent utterances; returns 'auto' when inconclusive."""
    if not recent_texts:
        return "auto"
    blob = _strip_accents_basic(" ".join(recent_texts))
    scores: Dict[str, int] = {}
    for dom, keywords in _DOMAIN_KEYWORDS.items():
        hits = sum(1 for kw in keywords if kw in blob)
        if hits > 0:
            scores[dom] = hits
    if not scores:
        return "auto"
    best_dom, best_score = max(scores.items(), key=lambda kv: kv[1])
    if best_score >= 1:
        return best_dom
    return "auto"


class InterpreterMemory:
    """Thread-safe SQLite (+ FTS5) store for approved phrases, glossary terms, pending reviews, and auto vocab."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else default_memory_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._fts_enabled = False
        self._glossary_cache: Dict[
            Tuple[str, str], List[Tuple[str, str, str, re.Pattern[str], re.Pattern[str]]]
        ] = {}
        self._init_schema()
        self.seed_builtin_knowledge()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA synchronous=NORMAL;")
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS approved_phrases (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    src_lang TEXT NOT NULL,
                    tgt_lang TEXT NOT NULL,
                    norm_source TEXT NOT NULL,
                    source_text TEXT NOT NULL,
                    target_text TEXT NOT NULL,
                    domain TEXT NOT NULL DEFAULT 'auto',
                    hits INTEGER NOT NULL DEFAULT 0,
                    updated_at REAL NOT NULL,
                    UNIQUE(src_lang, tgt_lang, norm_source)
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS glossary_terms (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    src_lang TEXT NOT NULL,
                    tgt_lang TEXT NOT NULL,
                    source_term TEXT NOT NULL,
                    target_term TEXT NOT NULL,
                    domain TEXT NOT NULL DEFAULT 'auto',
                    updated_at REAL NOT NULL,
                    UNIQUE(src_lang, tgt_lang, source_term COLLATE NOCASE)
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS pending_reviews (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    src_lang TEXT NOT NULL,
                    tgt_lang TEXT NOT NULL,
                    source_text TEXT NOT NULL,
                    suggested_target TEXT NOT NULL,
                    domain TEXT NOT NULL DEFAULT 'auto',
                    created_at REAL NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS auto_vocab (
                    term TEXT PRIMARY KEY,
                    lang TEXT NOT NULL,
                    domain TEXT NOT NULL DEFAULT 'auto',
                    call_count INTEGER NOT NULL DEFAULT 1,
                    last_call_id TEXT NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            try:
                cur.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS approved_phrases_fts USING fts5(
                        phrase_id UNINDEXED,
                        src_lang UNINDEXED,
                        tgt_lang UNINDEXED,
                        source_text,
                        target_text
                    )
                    """
                )
                self._fts_enabled = True
            except sqlite3.OperationalError as exc:
                logger.warning("SQLite FTS5 no disponible (%s); usando búsqueda LIKE.", exc)
                self._fts_enabled = False
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass

    # --- Exact Cache & RAG Lookup ---

    def lookup_exact_phrase(self, source_text: str, src_lang: str, tgt_lang: str) -> Optional[str]:
        norm = _normalize_phrase(source_text)
        if not norm:
            return None
        with self._lock:
            row = self._conn.execute(
                """
                SELECT id, target_text FROM approved_phrases
                WHERE src_lang = ? AND tgt_lang = ? AND norm_source = ?
                """,
                (src_lang, tgt_lang, norm),
            ).fetchone()
            if not row:
                return None
            self._conn.execute(
                "UPDATE approved_phrases SET hits = hits + 1 WHERE id = ?",
                (row["id"],),
            )
            self._conn.commit()
            return str(row["target_text"])

    def retrieve_similar_examples(
        self,
        query_text: str,
        src_lang: Optional[str] = None,
        tgt_lang: Optional[str] = None,
        limit: int = 4,
    ) -> List[Tuple[str, str]]:
        tokens = [t for t in re.findall(r"[A-Za-zÀ-ÿ0-9]{3,}", query_text or "") if t.lower() not in _STOPWORDS]
        with self._lock:
            if self._fts_enabled and tokens:
                fts_query = " OR ".join(f'"{t}"' for t in tokens[:8])
                sql = "SELECT source_text, target_text FROM approved_phrases_fts WHERE approved_phrases_fts MATCH ?"
                params: List[Any] = [fts_query]
                if src_lang and tgt_lang:
                    sql += " AND src_lang = ? AND tgt_lang = ?"
                    params.extend([src_lang, tgt_lang])
                sql += " ORDER BY rank LIMIT ?"
                params.append(limit)
                try:
                    rows = self._conn.execute(sql, params).fetchall()
                    if rows:
                        return [(str(r["source_text"]), str(r["target_text"])) for r in rows]
                except sqlite3.OperationalError:
                    pass

            # Fallback: most used approved phrases
            sql = "SELECT source_text, target_text FROM approved_phrases"
            params = []
            if src_lang and tgt_lang:
                sql += " WHERE src_lang = ? AND tgt_lang = ?"
                params.extend([src_lang, tgt_lang])
            sql += " ORDER BY hits DESC, updated_at DESC LIMIT ?"
            params.append(limit)
            rows = self._conn.execute(sql, params).fetchall()
            return [(str(r["source_text"]), str(r["target_text"])) for r in rows]

    def _get_compiled_glossary(
        self, src_lang: str, tgt_lang: str
    ) -> List[Tuple[str, str, str, re.Pattern[str], re.Pattern[str]]]:
        """Return RAM-cached compiled regex entries for (src_lang, tgt_lang)."""
        key = (src_lang, tgt_lang)
        with self._lock:
            cached = self._glossary_cache.get(key)
            if cached is not None:
                return cached
            rows = self._conn.execute(
                """
                SELECT source_term, target_term FROM glossary_terms
                WHERE src_lang = ? AND tgt_lang = ?
                ORDER BY LENGTH(source_term) DESC
                """,
                key,
            ).fetchall()
            compiled: List[Tuple[str, str, str, re.Pattern[str], re.Pattern[str]]] = []
            for r in rows:
                src_term = str(r["source_term"]).strip()
                tgt_term = str(r["target_term"]).strip()
                if not src_term or not tgt_term:
                    continue
                compiled.append((
                    _normalize_phrase(src_term),
                    src_term,
                    tgt_term,
                    re.compile(rf"\b{re.escape(src_term)}\b", re.I),
                    re.compile(rf"\b{re.escape(tgt_term)}\b", re.I),
                ))
            self._glossary_cache[key] = compiled
            return compiled

    def apply_learned_terms(self, source_text: str, translated_text: str, src_lang: str, tgt_lang: str) -> str:
        if not source_text or not translated_text or src_lang == tgt_lang:
            return translated_text
        entries = self._get_compiled_glossary(src_lang, tgt_lang)
        norm_src = _normalize_phrase(source_text)
        if norm_src:
            for entry_norm, _, tgt_term, _, _ in entries:
                if entry_norm == norm_src:
                    return tgt_term

        out = translated_text
        for _, _, tgt_term, src_pat, tgt_pat in entries:
            if not src_pat.search(source_text):
                continue
            if tgt_pat.search(out):
                continue
            if src_pat.search(out):
                out = src_pat.sub(tgt_term, out)
        return out

    def get_learned_stt_terms(self, domain: str = "auto", limit: int = 20) -> List[str]:
        terms: List[str] = []
        seen = set()
        with self._lock:
            g_rows = self._conn.execute(
                "SELECT source_term, target_term FROM glossary_terms ORDER BY updated_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            for r in g_rows:
                for val in (r["source_term"], r["target_term"]):
                    clean = str(val).strip()
                    if clean and clean.lower() not in seen:
                        seen.add(clean.lower())
                        terms.append(clean)

            if domain != "auto":
                v_rows = self._conn.execute(
                    """
                    SELECT term FROM auto_vocab
                    WHERE call_count >= ? AND (domain = ? OR domain = 'auto')
                    ORDER BY call_count DESC, updated_at DESC
                    LIMIT ?
                    """,
                    (_MIN_CALLS_FOR_AUTO_VOCAB, domain, limit),
                ).fetchall()
            else:
                v_rows = self._conn.execute(
                    """
                    SELECT term FROM auto_vocab
                    WHERE call_count >= ?
                    ORDER BY call_count DESC, updated_at DESC
                    LIMIT ?
                    """,
                    (_MIN_CALLS_FOR_AUTO_VOCAB, limit),
                ).fetchall()
            for r in v_rows:
                clean = str(r["term"]).strip()
                if clean and clean.lower() not in seen:
                    seen.add(clean.lower())
                    terms.append(clean)
        return terms[:limit]

    # --- Auto-learning observation (anonymized + 3-call threshold) ---

    def observe_utterance(self, call_id: str, text: str, lang: str, domain: str = "auto") -> None:
        cleaned = _anonymize_text(text)
        raw_tokens = re.findall(r"\b[A-Za-zÀ-ÿ]{2,24}\b", cleaned)
        candidates: List[str] = []
        seen_turn = set()
        for tok in raw_tokens:
            is_acronym = tok.isupper() and 2 <= len(tok) <= 6
            low = tok.lower()
            if not is_acronym and (len(low) < 5 or _strip_accents_basic(low) in _STOPWORDS):
                continue
            key = tok if is_acronym else low
            if key.lower() not in seen_turn:
                seen_turn.add(key.lower())
                candidates.append(key)

        if not candidates:
            return

        now = time.time()
        with self._lock:
            for term in candidates:
                row = self._conn.execute(
                    "SELECT call_count, last_call_id FROM auto_vocab WHERE term = ?",
                    (term,),
                ).fetchone()
                if row is None:
                    self._conn.execute(
                        """
                        INSERT INTO auto_vocab(term, lang, domain, call_count, last_call_id, updated_at)
                        VALUES (?, ?, ?, 1, ?, ?)
                        """,
                        (term, lang, domain, call_id, now),
                    )
                elif row["last_call_id"] != call_id:
                    self._conn.execute(
                        """
                        UPDATE auto_vocab
                        SET call_count = call_count + 1, last_call_id = ?, domain = ?, updated_at = ?
                        WHERE term = ?
                        """,
                        (call_id, domain if domain != "auto" else "auto", now, term),
                    )

            total = self._conn.execute("SELECT COUNT(*) FROM auto_vocab").fetchone()[0]
            if total > _MAX_AUTO_VOCAB:
                excess = total - _MAX_AUTO_VOCAB
                self._conn.execute(
                    """
                    DELETE FROM auto_vocab WHERE term IN (
                        SELECT term FROM auto_vocab ORDER BY call_count ASC, updated_at ASC LIMIT ?
                    )
                    """,
                    (excess,),
                )
            self._conn.commit()

    # --- User Review & CRUD Actions ---

    def approve_phrase(
        self,
        source_text: str,
        target_text: str,
        src_lang: str,
        tgt_lang: str,
        domain: str = "auto",
    ) -> int:
        src = (source_text or "").strip()
        tgt = (target_text or "").strip()
        norm = _normalize_phrase(src)
        if not src or not tgt or not norm:
            raise ValueError("Texto origen y traducción no pueden estar vacíos.")

        now = time.time()
        with self._lock:
            existing = self._conn.execute(
                "SELECT id FROM approved_phrases WHERE src_lang = ? AND tgt_lang = ? AND norm_source = ?",
                (src_lang, tgt_lang, norm),
            ).fetchone()
            if existing:
                phrase_id = int(existing["id"])
                self._conn.execute(
                    """
                    UPDATE approved_phrases
                    SET source_text = ?, target_text = ?, domain = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (src, tgt, domain, now, phrase_id),
                )
                if self._fts_enabled:
                    self._conn.execute("DELETE FROM approved_phrases_fts WHERE phrase_id = ?", (phrase_id,))
            else:
                cur = self._conn.execute(
                    """
                    INSERT INTO approved_phrases(src_lang, tgt_lang, norm_source, source_text, target_text, domain, hits, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, 1, ?)
                    """,
                    (src_lang, tgt_lang, norm, src, tgt, domain, now),
                )
                phrase_id = int(cur.lastrowid)

            if self._fts_enabled:
                self._conn.execute(
                    """
                    INSERT INTO approved_phrases_fts(phrase_id, src_lang, tgt_lang, source_text, target_text)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (phrase_id, src_lang, tgt_lang, src, tgt),
                )
            self._conn.commit()
            return phrase_id

    def add_term(
        self,
        source_term: str,
        target_term: str,
        src_lang: str,
        tgt_lang: str,
        domain: str = "auto",
    ) -> int:
        src = (source_term or "").strip()
        tgt = (target_term or "").strip()
        if not src or not tgt:
            raise ValueError("El término y su traducción son obligatorios.")

        now = time.time()
        with self._lock:
            existing = self._conn.execute(
                "SELECT id FROM glossary_terms WHERE src_lang = ? AND tgt_lang = ? AND source_term = ? COLLATE NOCASE",
                (src_lang, tgt_lang, src),
            ).fetchone()
            if existing:
                term_id = int(existing["id"])
                self._conn.execute(
                    """
                    UPDATE glossary_terms SET source_term = ?, target_term = ?, domain = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (src, tgt, domain, now, term_id),
                )
            else:
                cur = self._conn.execute(
                    """
                    INSERT INTO glossary_terms(src_lang, tgt_lang, source_term, target_term, domain, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (src_lang, tgt_lang, src, tgt, domain, now),
                )
                term_id = int(cur.lastrowid)
            self._conn.commit()
            self._glossary_cache.clear()
            return term_id

    def flag_pending(
        self,
        source_text: str,
        suggested_target: str,
        src_lang: str,
        tgt_lang: str,
        domain: str = "auto",
    ) -> int:
        src = (source_text or "").strip()
        tgt = (suggested_target or "").strip()
        if not src:
            raise ValueError("El texto origen no puede estar vacío.")
        now = time.time()
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO pending_reviews(src_lang, tgt_lang, source_text, suggested_target, domain, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (src_lang, tgt_lang, src, tgt, domain, now),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def resolve_pending(
        self,
        pending_id: int,
        mode: str,
        source_text: Optional[str] = None,
        target_text: Optional[str] = None,
    ) -> None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM pending_reviews WHERE id = ?",
                (pending_id,),
            ).fetchone()
            if not row:
                return
            self._conn.execute("DELETE FROM pending_reviews WHERE id = ?", (pending_id,))
            self._conn.commit()

        if mode == "discard":
            return

        src = (source_text if source_text is not None else row["source_text"]).strip()
        tgt = (target_text if target_text is not None else row["suggested_target"]).strip()
        if mode == "term":
            self.add_term(src, tgt, row["src_lang"], row["tgt_lang"], row["domain"])
        else:
            self.approve_phrase(src, tgt, row["src_lang"], row["tgt_lang"], row["domain"])

    def delete_phrase(self, phrase_id: int) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM approved_phrases WHERE id = ?", (phrase_id,))
            if self._fts_enabled:
                self._conn.execute("DELETE FROM approved_phrases_fts WHERE phrase_id = ?", (phrase_id,))
            self._conn.commit()

    def delete_term(self, term_id: int) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM glossary_terms WHERE id = ?", (term_id,))
            self._conn.commit()
            self._glossary_cache.clear()

    def clear_all(self) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM approved_phrases")
            self._conn.execute("DELETE FROM glossary_terms")
            self._conn.execute("DELETE FROM pending_reviews")
            self._conn.execute("DELETE FROM auto_vocab")
            if self._fts_enabled:
                self._conn.execute("DELETE FROM approved_phrases_fts")
            self._conn.commit()
            self._glossary_cache.clear()

    def seed_builtin_knowledge(self, force: bool = False) -> Dict[str, int]:
        """Idempotently populate SQLite + FTS5 with the built-in interpreting corpus and glossaries."""
        from whisperlivekit.interpreter.seed_corpus import (
            SEED_APPROVED_PHRASES,
            SEED_GLOSSARY_TERMS,
            SEED_VERSION,
        )

        added_terms = 0
        added_phrases = 0
        now = time.time()

        with self._lock:
            if not force:
                row = self._conn.execute(
                    "SELECT value FROM meta WHERE key = 'seed_version'"
                ).fetchone()
                if row and row["value"] == SEED_VERSION:
                    return {"terms": 0, "phrases": 0}

            for src_lang, tgt_lang, src_term, tgt_term, domain in SEED_GLOSSARY_TERMS:
                cur = self._conn.execute(
                    """
                    INSERT OR IGNORE INTO glossary_terms(src_lang, tgt_lang, source_term, target_term, domain, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (src_lang, tgt_lang, src_term.strip(), tgt_term.strip(), domain, now),
                )
                if cur.rowcount > 0:
                    added_terms += 1

            for src_lang, tgt_lang, src_text, tgt_text, domain in SEED_APPROVED_PHRASES:
                src = src_text.strip()
                tgt = tgt_text.strip()
                norm = _normalize_phrase(src)
                if not norm or not tgt:
                    continue
                cur = self._conn.execute(
                    """
                    INSERT OR IGNORE INTO approved_phrases(src_lang, tgt_lang, norm_source, source_text, target_text, domain, hits, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, 1, ?)
                    """,
                    (src_lang, tgt_lang, norm, src, tgt, domain, now),
                )
                if cur.rowcount > 0:
                    added_phrases += 1
                    if self._fts_enabled:
                        self._conn.execute(
                            """
                            INSERT INTO approved_phrases_fts(phrase_id, src_lang, tgt_lang, source_text, target_text)
                            VALUES (?, ?, ?, ?, ?)
                            """,
                            (int(cur.lastrowid), src_lang, tgt_lang, src, tgt),
                        )

            self._conn.execute(
                """
                INSERT INTO meta(key, value) VALUES ('seed_version', ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (SEED_VERSION,),
            )
            self._conn.commit()
            self._glossary_cache.clear()

        return {"terms": added_terms, "phrases": added_phrases}

    def get_summary(self) -> Dict[str, Any]:
        with self._lock:
            pending = [
                dict(r)
                for r in self._conn.execute(
                    "SELECT * FROM pending_reviews ORDER BY created_at DESC LIMIT 100"
                ).fetchall()
            ]
            phrases = [
                dict(r)
                for r in self._conn.execute(
                    "SELECT id, src_lang, tgt_lang, source_text, target_text, domain, hits FROM approved_phrases ORDER BY updated_at DESC LIMIT 150"
                ).fetchall()
            ]
            terms = [
                dict(r)
                for r in self._conn.execute(
                    "SELECT id, src_lang, tgt_lang, source_term, target_term, domain FROM glossary_terms ORDER BY updated_at DESC LIMIT 300"
                ).fetchall()
            ]
            auto_total = self._conn.execute("SELECT COUNT(*) FROM auto_vocab").fetchone()[0]
            auto_active = self._conn.execute(
                "SELECT COUNT(*) FROM auto_vocab WHERE call_count >= ?",
                (_MIN_CALLS_FOR_AUTO_VOCAB,),
            ).fetchone()[0]
            top_vocab = [
                dict(r)
                for r in self._conn.execute(
                    "SELECT term, lang, call_count FROM auto_vocab WHERE call_count >= ? ORDER BY call_count DESC LIMIT 30",
                    (_MIN_CALLS_FOR_AUTO_VOCAB,),
                ).fetchall()
            ]

        return {
            "pending": pending,
            "phrases": phrases,
            "terms": terms,
            "auto_vocab_total": int(auto_total),
            "auto_vocab_active": int(auto_active),
            "top_vocab": top_vocab,
        }

    def export_bundle(self) -> Dict[str, Any]:
        """Return full approved phrases and glossary terms as a portable JSON-serializable dict."""
        with self._lock:
            phrases = [
                dict(r)
                for r in self._conn.execute(
                    "SELECT src_lang, tgt_lang, source_text, target_text, domain FROM approved_phrases ORDER BY id ASC"
                ).fetchall()
            ]
            terms = [
                dict(r)
                for r in self._conn.execute(
                    "SELECT src_lang, tgt_lang, source_term, target_term, domain FROM glossary_terms ORDER BY id ASC"
                ).fetchall()
            ]
        return {"version": 1, "phrases": phrases, "terms": terms}

    def export_csv(self) -> str:
        """Return all approved phrases and glossary terms formatted as UTF-8 CSV."""
        bundle = self.export_bundle()
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["type", "src_lang", "tgt_lang", "source", "target", "domain"])
        for ph in bundle["phrases"]:
            writer.writerow([
                "phrase",
                ph["src_lang"],
                ph["tgt_lang"],
                ph["source_text"],
                ph["target_text"],
                ph.get("domain") or "auto",
            ])
        for tm in bundle["terms"]:
            writer.writerow([
                "term",
                tm["src_lang"],
                tm["tgt_lang"],
                tm["source_term"],
                tm["target_term"],
                tm.get("domain") or "auto",
            ])
        return buf.getvalue()

    def import_bundle(self, data: Dict[str, Any]) -> Dict[str, int]:
        """Import approved phrases and glossary terms from an exported JSON bundle."""
        added_phrases = 0
        added_terms = 0
        for ph in data.get("phrases") or []:
            if not isinstance(ph, dict):
                continue
            src = (ph.get("source_text") or "").strip()
            tgt = (ph.get("target_text") or "").strip()
            if not src or not tgt:
                continue
            try:
                self.approve_phrase(
                    src,
                    tgt,
                    ph.get("src_lang", "en"),
                    ph.get("tgt_lang", "es"),
                    ph.get("domain", "auto"),
                )
                added_phrases += 1
            except ValueError:
                continue
        for tm in data.get("terms") or []:
            if not isinstance(tm, dict):
                continue
            src = (tm.get("source_term") or "").strip()
            tgt = (tm.get("target_term") or "").strip()
            if not src or not tgt:
                continue
            try:
                self.add_term(
                    src,
                    tgt,
                    tm.get("src_lang", "en"),
                    tm.get("tgt_lang", "es"),
                    tm.get("domain", "auto"),
                )
                added_terms += 1
            except ValueError:
                continue
        return {"phrases": added_phrases, "terms": added_terms}

    def import_csv(self, csv_text: str) -> Dict[str, int]:
        """Import phrases and glossary terms from CSV text exported by Interpret-AtEase."""
        cleaned = (csv_text or "").lstrip("\ufeff")
        reader = csv.DictReader(io.StringIO(cleaned))
        added_phrases = 0
        added_terms = 0
        for row in reader:
            if not isinstance(row, dict):
                continue
            kind = (row.get("type") or "phrase").strip().lower()
            src = (row.get("source") or row.get("source_text") or row.get("source_term") or "").strip()
            tgt = (row.get("target") or row.get("target_text") or row.get("target_term") or "").strip()
            src_lang = (row.get("src_lang") or "en").strip().lower()
            tgt_lang = (row.get("tgt_lang") or ("es" if src_lang == "en" else "en")).strip().lower()
            domain = (row.get("domain") or "auto").strip().lower() or "auto"
            if not src or not tgt:
                continue
            try:
                if kind == "term":
                    self.add_term(src, tgt, src_lang, tgt_lang, domain)
                    added_terms += 1
                else:
                    self.approve_phrase(src, tgt, src_lang, tgt_lang, domain)
                    added_phrases += 1
            except ValueError:
                continue
        return {"phrases": added_phrases, "terms": added_terms}
