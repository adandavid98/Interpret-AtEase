"""Headless CI smoke checks for Interpret-AtEase (runs on Linux & Windows without GPU/PyTorch)."""

import tempfile
import threading
from pathlib import Path

from fastapi.testclient import TestClient

from whisperlivekit.interpreter.domains import normalize_spanish_regionalisms
from whisperlivekit.interpreter.medications import repair_medication_stt
from whisperlivekit.interpreter.server import create_app


def main() -> None:
    assert (
        repair_medication_stt("Yes, paracetal, parasitamol, ibuprofin.", "en", True)
        == "Yes, paracetamol, paracetamol, ibuprofen."
    )
    assert "fiebre" in normalize_spanish_regionalisms("Tengo gripa y calentura").lower()

    with tempfile.TemporaryDirectory(prefix="ci_wlk_", ignore_cleanup_errors=True) as td:
        evt = threading.Event()
        app = create_app(shutdown_event=evt, memory_db_path=Path(td) / "mem.db")
        with TestClient(app) as client:
            assert client.get("/api/health").status_code == 200
            ui = client.get("/")
            assert ui.status_code == 200 and "Interpret-AtEase" in ui.text
            assert 'data-edit-field="orig"' in ui.text
            assert client.get("/favicon.png").status_code == 200
            assert client.get("/api/config").json()["silence_ms"] == 800
            assert client.get("/api/logs").status_code == 200
            assert client.post("/api/shutdown?immediate=true").status_code == 200

    print("CI_INTERPRET_ATEASE_OK")


if __name__ == "__main__":
    main()
