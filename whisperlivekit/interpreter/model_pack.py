"""Option B model pack manager: downloads pre-converted models once from GitHub Releases."""

from __future__ import annotations

import hashlib
import logging
import os
import sys
import threading
import zipfile
from pathlib import Path
from typing import Callable, List, Optional

logger = logging.getLogger(__name__)

_DEFAULT_GITHUB_PACK_URL = (
    "https://github.com/adandavid98/Interpret-AtEase/releases/download/models-v1/models-pack-v1.zip"
)
_EXPECTED_PACK_SHA256 = "7d7891b3c51d46bf2165ebf6f6dd79bfbf34f440599be796f08493900d05c6f7"
_ZIPFORMER_FILES = ("encoder.onnx", "decoder.onnx", "joiner.onnx", "tokens.txt")
_download_lock = threading.Lock()


def get_expected_pack_sha256(url: Optional[str] = None) -> str:
    """Return expected SHA-256 hex digest when verifying models-pack-v1.zip integrity."""
    env_hash = (os.environ.get("INTERPRET_ATEASE_MODELS_SHA256") or "").strip().lower()
    if env_hash:
        return env_hash
    target_url = (url or get_models_pack_url()).strip()
    if target_url == _DEFAULT_GITHUB_PACK_URL:
        return _EXPECTED_PACK_SHA256
    return ""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(1024 * 1024)
            if not block:
                break
            h.update(block)
    return h.hexdigest().lower()


def get_models_pack_url() -> str:
    """Return configured Option B GitHub Release model pack URL."""
    return (os.environ.get("INTERPRET_ATEASE_MODELS_URL") or _DEFAULT_GITHUB_PACK_URL).strip()


def models_root() -> Path:
    """Return target writable directory where downloaded Option B models are stored."""
    override = (os.environ.get("INTERPRET_ATEASE_MODELS_DIR") or "").strip()
    if override:
        return Path(override)
    base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / ".cache"))
    return base / "WhisperLiveKit" / "models"


def _search_roots() -> List[Path]:
    override = (os.environ.get("INTERPRET_ATEASE_MODELS_DIR") or "").strip()
    if override:
        return [Path(override)]

    roots: List[Path] = []
    if getattr(sys, "frozen", False):
        exe_models = Path(sys.executable).resolve().parent / "models"
        roots.append(exe_models)
    roots.append(models_root())
    return roots


def _has_zipformer_files(directory: Path) -> bool:
    return directory.is_dir() and all((directory / name).is_file() for name in _ZIPFORMER_FILES)


def _has_opus_files(directory: Path) -> bool:
    return (
        directory.is_dir()
        and (directory / "en-es" / "model.bin").is_file()
        and (directory / "es-en" / "model.bin").is_file()
    )


def find_local_zipformer_dir(lang: str) -> Optional[Path]:
    """Return local folder with Zipformer EN or ES ONNX files if already present."""
    sub = f"zipformer-{lang}"
    for root in _search_roots():
        cand = root / sub
        if _has_zipformer_files(cand):
            return cand
    return None


def find_local_opus_root() -> Optional[Path]:
    """Return local ct2_opus_mt folder if pre-converted int8 models exist."""
    for root in _search_roots():
        cand = root / "ct2_opus_mt"
        if _has_opus_files(cand):
            return cand

    if not (os.environ.get("INTERPRET_ATEASE_MODELS_DIR") or "").strip():
        base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / ".cache"))
        legacy_cand = base / "WhisperLiveKit" / "ct2_opus_mt"
        if _has_opus_files(legacy_cand):
            return legacy_cand
    return None


def _safe_extract_zip(archive_path: Path, dest_dir: Path) -> None:
    dest_resolved = dest_dir.resolve()
    dest_resolved.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path, "r") as zf:
        for member in zf.infolist():
            member_path = (dest_resolved / member.filename).resolve()
            if not (member_path == dest_resolved or str(member_path).startswith(str(dest_resolved) + os.sep)):
                raise RuntimeError(f"Unsafe archive entry blocked: {member.filename}")
        zf.extractall(dest_resolved)


def ensure_model_pack(status_cb: Optional[Callable[[str], None]] = None) -> bool:
    """Download and extract Option B models-pack-v1.zip once if any local model is missing."""
    if (
        find_local_zipformer_dir("en") is not None
        and find_local_zipformer_dir("es") is not None
        and find_local_opus_root() is not None
    ):
        return True

    url = get_models_pack_url()
    if not url:
        return False

    with _download_lock:
        if (
            find_local_zipformer_dir("en") is not None
            and find_local_zipformer_dir("es") is not None
            and find_local_opus_root() is not None
        ):
            return True

        target_root = models_root()
        target_root.mkdir(parents=True, exist_ok=True)
        tmp_zip = target_root / "models-pack-v1.zip.tmp"
        expected_sha = get_expected_pack_sha256(url)

        try:
            import requests

            if status_cb:
                status_cb("Descargando modelos de voz y traducción desde GitHub (única vez)...")
            logger.info("Descargando paquete de modelos desde %s", url)

            existing_bytes = tmp_zip.stat().st_size if tmp_zip.is_file() else 0
            req_headers = {"Range": f"bytes={existing_bytes}-"} if existing_bytes > 0 else {}

            with requests.get(
                url,
                headers=req_headers,
                stream=True,
                timeout=(15, 60),
                allow_redirects=True,
            ) as resp:
                if resp.status_code == 416 and existing_bytes > 0:
                    if expected_sha and _sha256_file(tmp_zip) == expected_sha:
                        downloaded = existing_bytes
                    else:
                        tmp_zip.unlink(missing_ok=True)
                        return False
                elif resp.status_code >= 400:
                    logger.warning(
                        "No se pudo descargar models-pack-v1.zip (%s): HTTP %s",
                        url,
                        resp.status_code,
                    )
                    return False
                else:
                    resuming = resp.status_code == 206 and existing_bytes > 0
                    mode = "ab" if resuming else "wb"
                    content_len = int(resp.headers.get("content-length") or 0)
                    downloaded = existing_bytes if resuming else 0
                    total = (existing_bytes + content_len) if (resuming and content_len > 0) else content_len
                    last_pct = -1
                    with open(tmp_zip, mode) as fh:
                        for chunk in resp.iter_content(chunk_size=1024 * 256):
                            if not chunk:
                                continue
                            fh.write(chunk)
                            downloaded += len(chunk)
                            if status_cb and total > 0:
                                pct = int(downloaded * 100 / total)
                                if pct >= last_pct + 5 or pct == 100:
                                    last_pct = pct
                                    mb_done = downloaded / (1024 * 1024)
                                    mb_tot = total / (1024 * 1024)
                                    status_cb(
                                        f"Descargando modelos (única vez): {pct}% ({mb_done:.0f} / {mb_tot:.0f} MB)..."
                                    )

            if expected_sha:
                if status_cb:
                    status_cb("Verificando integridad SHA-256 de modelos...")
                actual_sha = _sha256_file(tmp_zip)
                if actual_sha != expected_sha:
                    logger.error(
                        "SHA-256 inválido en models-pack-v1.zip (esperado=%s, actual=%s)",
                        expected_sha,
                        actual_sha,
                    )
                    tmp_zip.unlink(missing_ok=True)
                    return False

            if status_cb:
                status_cb("Extrayendo modelos locales en %LOCALAPPDATA%...")
            _safe_extract_zip(tmp_zip, target_root)
            tmp_zip.unlink(missing_ok=True)
            logger.info("Paquete de modelos listo en %s", target_root)
            return (
                find_local_zipformer_dir("en") is not None
                and find_local_zipformer_dir("es") is not None
                and find_local_opus_root() is not None
            )
        except Exception as exc:
            logger.warning("Fallo descargando models-pack-v1.zip (progreso conservado): %s", exc)
            return False
