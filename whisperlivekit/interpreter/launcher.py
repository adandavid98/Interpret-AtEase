"""Desktop-style launcher that starts the local server and exits when the app window closes."""

from __future__ import annotations

import argparse
import logging
import multiprocessing
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path
from typing import Optional

import uvicorn

from whisperlivekit.interpreter.server import configure_interpreter_logging, create_app


def _ensure_stdio() -> None:
    """Redirect None stdio streams when launched via pythonw.exe / windowed EXE."""
    if sys.stdout is None or sys.stderr is None:
        log_dir = Path(os.environ.get("LOCALAPPDATA") or tempfile.gettempdir()) / "WhisperLiveKit"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = open(log_dir / "interpreter.log", "a", encoding="utf-8", buffering=1)
        if sys.stdout is None:
            sys.stdout = log_file
        if sys.stderr is None:
            sys.stderr = log_file


_ensure_stdio()
configure_interpreter_logging()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("whisperlivekit.interpreter.launcher")


def _find_free_port(preferred: int = 8765) -> int:
    for port in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("127.0.0.1", port))
                return sock.getsockname()[1]
            except OSError:
                continue
    return preferred


def _find_app_browser() -> Optional[str]:
    candidates = [
        Path(os.environ.get("PROGRAMFILES", "")) / "Google/Chrome/Application/chrome.exe",
        Path(os.environ.get("PROGRAMFILES(X86)", "")) / "Google/Chrome/Application/chrome.exe",
        Path(os.environ.get("LOCALAPPDATA", "")) / "Google/Chrome/Application/chrome.exe",
        Path(os.environ.get("PROGRAMFILES(X86)", "")) / "Microsoft/Edge/Application/msedge.exe",
        Path(os.environ.get("PROGRAMFILES", "")) / "Microsoft/Edge/Application/msedge.exe",
        Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft/Edge/Application/msedge.exe",
        Path(os.environ.get("PROGRAMFILES", "")) / "BraveSoftware/Brave-Browser/Application/brave.exe",
        Path(os.environ.get("LOCALAPPDATA", "")) / "BraveSoftware/Brave-Browser/Application/brave.exe",
    ]
    for path in candidates:
        if path and path.is_file():
            return str(path)
    for exe in ("chrome", "msedge", "brave"):
        found = shutil.which(exe)
        if found:
            return found
    return None


def _wait_for_server(url: str, timeout_s: float = 15.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/api/health", timeout=1.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.15)
    return False


class _ManagedServer(uvicorn.Server):
    def install_signal_handlers(self) -> None:
        # Signal handlers are managed in the main launcher thread.
        return


def main(argv: Optional[list[str]] = None) -> None:
    multiprocessing.freeze_support()
    parser = argparse.ArgumentParser(description="Interpret-AtEase local launcher")
    parser.add_argument("--port", type=int, default=8765, help="Preferred localhost port")
    parser.add_argument("--no-browser", action="store_true", help="Run local server without opening browser UI")
    args, _ = parser.parse_known_args(argv)

    port = _find_free_port(args.port)
    url = f"http://127.0.0.1:{port}"
    shutdown_event = threading.Event()
    app = create_app(shutdown_event=shutdown_event)

    uv_config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=port,
        log_level="warning",
        log_config=None,
        ws="auto",
    )
    server = _ManagedServer(uv_config)
    server_thread = threading.Thread(target=server.run, name="wlk-uvicorn", daemon=True)
    server_thread.start()

    if not _wait_for_server(url):
        logger.error("El servidor local no respondió a tiempo.")
        server.should_exit = True
        server_thread.join(timeout=3.0)
        return

    if not args.no_browser:
        browser_exe = _find_app_browser()
        profile_dir = Path(tempfile.gettempdir()) / "wlk_interpreter_app_profile"

        if browser_exe:
            profile_dir.mkdir(parents=True, exist_ok=True)
            logger.info("Abriendo ventana de intérprete (%s) en %s", Path(browser_exe).name, url)
            subprocess.Popen(
                [
                    browser_exe,
                    f"--app={url}",
                    "--window-size=1320,840",
                    f"--user-data-dir={profile_dir}",
                    "--no-first-run",
                    "--no-default-browser-check",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        else:
            logger.info("Abriendo navegador predeterminado en %s", url)
            webbrowser.open(url)

    started_at = time.monotonic()
    connect_timeout_s = 30.0
    try:
        while not shutdown_event.is_set():
            ctrl = getattr(app.state, "controller", None)
            if (
                not args.no_browser
                and ctrl is not None
                and not ctrl.ever_connected
                and (time.monotonic() - started_at) > connect_timeout_s
            ):
                logger.warning("Ningún navegador se conectó tras %ss. Deteniendo servidor.", int(connect_timeout_s))
                break
            time.sleep(0.25)
    except KeyboardInterrupt:
        logger.info("Interrupción recibida. Cerrando...")
    finally:
        ctrl = getattr(app.state, "controller", None)
        if ctrl is not None:
            ctrl.close()
        server.should_exit = True
        server_thread.join(timeout=5.0)
        logger.info("Servidor detenido correctamente.")


if __name__ == "__main__":
    main()
