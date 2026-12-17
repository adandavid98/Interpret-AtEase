"""Headless CI smoke checks for Interpret-AtEase (runs on Linux & Windows without GPU/PyTorch)."""

import logging
from logging.handlers import RotatingFileHandler
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from whisperlivekit.interpreter.ai_booster import AIBoosterEngine
from whisperlivekit.interpreter.audio_capture import (
    _StatefulResampler,
    _StreamingVoiceEnhancer,
    _enhance_voip_audio,
)
from whisperlivekit.interpreter.domains import normalize_spanish_regionalisms
from whisperlivekit.interpreter.launcher import _StreamToLogger
from whisperlivekit.interpreter.medications import repair_medication_stt
from whisperlivekit.interpreter.memory import InterpreterMemory
from whisperlivekit.interpreter.model_pack import _sha256_file, get_expected_pack_sha256
from whisperlivekit.interpreter.server import APP_VERSION, configure_interpreter_logging, create_app
from whisperlivekit.interpreter.streaming_stt import (
    build_hotwords_string,
    choose_bilingual_language,
    encode_hotword_bpe,
)


def _test_pure_numpy_dsp() -> None:
    assert "scipy" not in sys.modules, "scipy must not be imported by interpreter modules"

    # 48 kHz -> 16 kHz across multiple uneven chunks
    rs48 = _StatefulResampler(48000, 16000)
    chunks_48 = [np.ones(1920, dtype=np.float32) * 0.25 for _ in range(5)]
    out_48 = np.concatenate([rs48.process(c) for c in chunks_48])
    assert len(out_48) == 3200, len(out_48)
    assert abs(float(out_48[-100:].mean()) - 0.25) < 0.02

    # 44.1 kHz -> 16 kHz continuity check
    rs44 = _StatefulResampler(44100, 16000)
    t = np.arange(44100, dtype=np.float64) / 44100.0
    sig44 = (0.3 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    parts44 = [rs44.process(sig44[i : i + 1764]) for i in range(0, len(sig44), 1764)]
    out44 = np.concatenate(parts44)
    assert 15990 <= len(out44) <= 16010, len(out44)

    # 80 Hz high-pass suppresses 40 Hz hum while smooth AGC boosts quiet 1 kHz voice cleanly
    enh = _StreamingVoiceEnhancer(16000)
    t16 = np.arange(16000, dtype=np.float64) / 16000.0
    hum = (0.4 * np.sin(2.0 * np.pi * 40.0 * t16)).astype(np.float32)
    hp_hum = np.concatenate([enh.highpass(hum[i : i + 512]) for i in range(0, 15872, 512)])
    assert float(np.sqrt(np.mean(hp_hum[1024:] ** 2))) < 0.08

    quiet_voice = (0.012 * np.sin(2.0 * np.pi * 1000.0 * t16)).astype(np.float32)
    boosted = np.concatenate(
        [enh.apply_agc(enh.highpass(quiet_voice[i : i + 512])) for i in range(0, 15872, 512)]
    )
    assert float(np.sqrt(np.mean(boosted[-2048:] ** 2))) > 0.025
    assert float(np.max(np.abs(boosted))) <= 0.98
    assert float(np.max(np.abs(_enhance_voip_audio(quiet_voice)))) <= 0.98


def _test_memory_ram_glossary(tmp_dir: Path) -> None:
    mem = InterpreterMemory(db_path=tmp_dir / "gloss.db")
    try:
        tid = mem.add_term("refill", "resurtido", "en", "es", domain="medical")
        assert ("en", "es") not in mem._glossary_cache
        # Exact override uses cached entry and populates RAM cache
        assert mem.apply_learned_terms("refill", "recarga", "en", "es") == "resurtido"
        assert ("en", "es") in mem._glossary_cache
        # Invalidation on delete_term
        mem.delete_term(tid)
        assert mem._glossary_cache == {}
    finally:
        mem.close()


def _test_stdio_logger_rollover(tmp_dir: Path) -> None:
    log_path = tmp_dir / "roll.log"
    root = logging.getLogger()
    before = list(root.handlers)
    try:
        configure_interpreter_logging(log_path)
        stdio_logger = logging.getLogger("wlk.stdio.test")
        stream = _StreamToLogger(stdio_logger, logging.INFO)
        stream.write("hello world\n")
        stream.flush()
        for h in root.handlers:
            if isinstance(h, RotatingFileHandler) and Path(h.baseFilename) == log_path.resolve():
                h.doRollover()
        assert log_path.is_file() and (tmp_dir / "roll.log.1").is_file()
    finally:
        for h in list(root.handlers):
            if h not in before:
                root.removeHandler(h)
                h.close()


def _test_model_pack_sha(tmp_dir: Path) -> None:
    sample = tmp_dir / "sample.bin"
    sample.write_bytes(b"interpret-atease-pack")
    assert len(_sha256_file(sample)) == 64
    assert len(get_expected_pack_sha256()) == 64


def _test_hotwords_bpe() -> None:
    vocab = {"\u2581pa", "ra", "ce", "ta", "mol", "\u2581co", "pay"}
    assert encode_hotword_bpe("paracetamol", vocab) == "\u2581pa ra ce ta mol"
    assert encode_hotword_bpe("unknownword", vocab) == ""
    hw = build_hotwords_string(["paracetamol", "paracetamol", "copay", "unknownword"], vocab)
    assert "\u2581pa ra ce ta mol :1.6" in hw and "\u2581co pay :1.6" in hw and hw.count("mol") == 1


def _test_memory_import_export(tmp_dir: Path) -> None:
    src_db = InterpreterMemory(db_path=tmp_dir / "src.db")
    dst_db = InterpreterMemory(db_path=tmp_dir / "dst.db")
    try:
        src_db.approve_phrase("Custom intake phrase", "Frase de ingreso personalizada", "en", "es", "medical")
        src_db.add_term("copay_custom", "copago personalizado", "en", "es", "insurance_finance")
        bundle = src_db.export_bundle()
        csv_text = src_db.export_csv()
        assert "Custom intake phrase" in csv_text and "copay_custom" in csv_text

        res_json = dst_db.import_bundle(bundle)
        assert res_json["phrases"] >= 1 and res_json["terms"] >= 1
        assert dst_db.lookup_exact_phrase("Custom intake phrase", "en", "es") == "Frase de ingreso personalizada"

        res_csv = dst_db.import_csv(csv_text)
        assert res_csv["phrases"] >= 1 and res_csv["terms"] >= 1
    finally:
        src_db.close()
        dst_db.close()


    # Zipformer-ES outputting English opener must never lock as Spanish
    lang1, margin1 = choose_bilingual_language("", "Those when you clad. Oh, you have to single.")
    assert lang1 == "en", (lang1, margin1)
    lang2, _ = choose_bilingual_language(
        "I heard somewhere that you dropped out",
        "I heard somewhere that you dropped out of college",
    )
    assert lang2 == "en", lang2
    lang3, _ = choose_bilingual_language("Tengo dolor", "Tengo dolor de estómago desde ayer")
    assert lang3 == "es", lang3
    lang4, _ = choose_bilingual_language(
        "Whatever possible, an interpreter should sit to the side",
        "estaría. Whatever possible, an interpreter should sit to the side",
    )
    assert lang4 == "en", lang4


def _test_groq_model_resolution() -> None:
    k1, b1, m1 = AIBoosterEngine.resolve_provider_credentials(
        "groq",
        {
            "api_key": "gsk_test123",
            "api_base_url": "https://api.groq.com/openai/v1",
            "api_translate_model": "gpt-4o-mini",
        },
    )
    assert k1 == "gsk_test123" and b1 == "https://api.groq.com/openai/v1" and m1 == "openai/gpt-oss-20b", (k1, b1, m1)
    k2, b2, m2 = AIBoosterEngine.resolve_provider_credentials(
        "groq",
        {
            "api_key": "gsk_test456",
            "api_base_url": "https://api.openai.com/v1",
            "api_translate_model": "gpt-4o-mini",
        },
    )
    assert k2 == "gsk_test456" and b2 == "https://api.groq.com/openai/v1" and m2 == "openai/gpt-oss-20b", (k2, b2, m2)


def main() -> None:
    assert (
        repair_medication_stt("Yes, paracetal, parasitamol, ibuprofin.", "en", True)
        == "Yes, paracetamol, paracetamol, ibuprofen."
    )
    assert "fiebre" in normalize_spanish_regionalisms("Tengo gripa y calentura").lower()

    _test_pure_numpy_dsp()
    _test_hotwords_bpe()
    _test_groq_model_resolution()

    with tempfile.TemporaryDirectory(prefix="ci_wlk_", ignore_cleanup_errors=True) as td:
        td_path = Path(td)
        _test_memory_ram_glossary(td_path)
        _test_memory_import_export(td_path)
        _test_stdio_logger_rollover(td_path)
        _test_model_pack_sha(td_path)

        evt = threading.Event()
        log_path = td_path / "interpreter.log"
        root = logging.getLogger()
        before_handlers = list(root.handlers)
        try:
            app = create_app(shutdown_event=evt, memory_db_path=td_path / "mem.db")
            with TestClient(app) as client:
                assert client.get("/api/health").status_code == 200
                ui = client.get("/")
                assert ui.status_code == 200 and "Interpret-AtEase" in ui.text
                assert 'data-edit-field="orig"' in ui.text
                assert 'id="jumpToLiveBtn"' in ui.text and 'id="loadOlderBar"' in ui.text
                assert "MAX_VISIBLE_TURNS" in ui.text and "/api/translate" in ui.text
                assert 'id="scratchpadBtn"' in ui.text and 'id="scratchpadPanel"' in ui.text
                assert 'id="pipBtn"' in ui.text and "documentPictureInPicture" in ui.text
                assert "extractCriticalDataFromTurn" in ui.text and "openFloatingPiP" in ui.text
                assert 'id="searchBar"' in ui.text and 'id="searchInput"' in ui.text
                assert 'id="importMemoryFile"' in ui.text and 'id="updateBadge"' in ui.text
                assert "checkAppUpdate" in ui.text
                assert client.get("/favicon.png").status_code == 200

                # Masked API keys & non-destructive blank saves
                r_save = client.post(
                    "/api/config",
                    json={"gemini_api_key": "AIzaSecretTest1234", "silence_ms": 800},
                    headers={"Origin": "http://127.0.0.1:8765"},
                )
                assert r_save.status_code == 200
                cfg = client.get("/api/config").json()
                assert cfg["silence_ms"] == 800
                assert cfg["has_gemini_key"] is True
                assert cfg["gemini_api_key"] == ""
                assert cfg["gemini_key_masked"].endswith("1234")

                # Blank update must preserve saved key
                client.post(
                    "/api/config",
                    json={"gemini_api_key": "", "silence_ms": 850},
                    headers={"Origin": "http://127.0.0.1:8765"},
                )
                cfg2 = client.get("/api/config").json()
                assert cfg2["has_gemini_key"] is True and cfg2["silence_ms"] == 850

                # Explicit clear flag removes saved key
                client.post(
                    "/api/config",
                    json={"clear_gemini_key": True},
                    headers={"Origin": "http://127.0.0.1:8765"},
                )
                assert client.get("/api/config").json()["has_gemini_key"] is False

                # Retranslate endpoint checks (validation, origin guard, cached phrase)
                assert client.post(
                    "/api/translate",
                    json={"text": "   ", "src_lang": "en"},
                    headers={"Origin": "http://127.0.0.1:8765"},
                ).status_code == 400
                assert client.post(
                    "/api/translate",
                    json={"text": "Good morning doctor", "src_lang": "en"},
                    headers={"Origin": "https://evil.example"},
                ).status_code == 403
                assert client.post(
                    "/api/memory/approve",
                    json={
                        "source_text": "Take one tablet daily",
                        "target_text": "Tome una tableta al día",
                        "src_lang": "en",
                        "tgt_lang": "es",
                    },
                    headers={"Origin": "http://127.0.0.1:8765"},
                ).status_code == 200
                r_tr = client.post(
                    "/api/translate",
                    json={"text": "Take one tablet daily", "src_lang": "en"},
                    headers={"Origin": "http://127.0.0.1:8765"},
                )
                assert r_tr.status_code == 200 and r_tr.json()["translation"] == "Tome una tableta al día"

                # Memory export/import & version check endpoints
                exp_json = client.get("/api/memory/export?format=json")
                assert exp_json.status_code == 200 and "phrases" in exp_json.json()
                exp_csv = client.get("/api/memory/export?format=csv")
                assert exp_csv.status_code == 200 and "type,src_lang,tgt_lang" in exp_csv.text
                imp_res = client.post(
                    "/api/memory/import",
                    json={"terms": [{"source_term": "xtest", "target_term": "xprueba", "src_lang": "en", "tgt_lang": "es"}]},
                    headers={"Origin": "http://127.0.0.1:8765"},
                )
                assert imp_res.status_code == 200 and imp_res.json()["imported"]["terms"] == 1
                ver = client.get("/api/version")
                assert ver.status_code == 200 and ver.json()["current"] == APP_VERSION

                # Origin protection blocks untrusted cross-origin POST/WS
                r_evil = client.post("/api/shutdown?immediate=true", headers={"Origin": "https://evil.example"})
                assert r_evil.status_code == 403 and not evt.is_set()

                assert client.get("/api/logs").status_code == 200
                assert client.post(
                    "/api/shutdown?immediate=true",
                    headers={"Origin": "http://127.0.0.1:8765"},
                ).status_code == 200
                assert evt.is_set()
        finally:
            for h in list(root.handlers):
                if h not in before_handlers:
                    root.removeHandler(h)
                    h.close()
        assert log_path.parent.is_dir()

    print("CI_INTERPRET_ATEASE_OK")


if __name__ == "__main__":
    main()
