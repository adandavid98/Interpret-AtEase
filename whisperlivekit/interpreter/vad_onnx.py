"""Pure-NumPy ONNX Runtime wrapper for Silero VAD (no PyTorch dependency)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np


def is_onnx_available() -> bool:
    """Return True if onnxruntime can be imported."""
    try:
        import onnxruntime  # noqa: F401
        return True
    except ImportError:
        return False


def _resolve_vad_model_path(model_path: Optional[str] = None, opset_version: int = 15) -> Path:
    if model_path is not None:
        return Path(model_path)

    model_name = "silero_vad.onnx" if opset_version == 16 else f"silero_vad_16k_op{opset_version}.onnx"
    candidates = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / "whisperlivekit" / "silero_vad_models" / model_name)
    candidates.append(Path(__file__).resolve().parent.parent / "silero_vad_models" / model_name)

    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"Silero VAD ONNX model not found ({model_name}). Checked: {[str(c) for c in candidates]}"
    )


class OnnxVadSession:
    """Shared stateless ONNX Runtime session for Silero VAD."""

    def __init__(self, path: str, force_onnx_cpu: bool = True) -> None:
        import onnxruntime

        opts = onnxruntime.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1

        if force_onnx_cpu and "CPUExecutionProvider" in onnxruntime.get_available_providers():
            self.session = onnxruntime.InferenceSession(
                path, providers=["CPUExecutionProvider"], sess_options=opts
            )
        else:
            self.session = onnxruntime.InferenceSession(path, sess_options=opts)

        self.path = path
        self.sample_rates = [16000] if "16k" in str(path) else [8000, 16000]


def load_onnx_vad_session(
    model_path: Optional[str] = None,
    opset_version: int = 15,
    force_onnx_cpu: bool = True,
) -> OnnxVadSession:
    """Load the Silero VAD ONNX session using numpy + onnxruntime only."""
    path = _resolve_vad_model_path(model_path=model_path, opset_version=opset_version)
    return OnnxVadSession(str(path), force_onnx_cpu=force_onnx_cpu)


class OnnxVadWrapper:
    """Per-channel stateful ONNX Runtime Silero VAD runner in pure NumPy."""

    def __init__(self, session: OnnxVadSession) -> None:
        self._shared_session = session
        self.sample_rates = session.sample_rates
        self.reset_states()

    @property
    def session(self):
        return self._shared_session.session

    def reset_states(self, batch_size: int = 1) -> None:
        self._state = np.zeros((2, batch_size, 128), dtype=np.float32)
        self._context = np.zeros((0, 0), dtype=np.float32)
        self._last_sr = 0
        self._last_batch_size = 0

    def __call__(self, x: np.ndarray, sr: int = 16000) -> float:
        arr = np.asarray(x, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[np.newaxis, :]
        elif arr.ndim > 2:
            raise ValueError(f"Too many dimensions for VAD audio chunk: {arr.ndim}")

        if sr != 16000 and (sr % 16000 == 0):
            step = sr // 16000
            arr = arr[:, ::step]
            sr = 16000

        if sr not in self.sample_rates:
            raise ValueError(f"Unsupported sampling rate {sr}. Supported: {self.sample_rates}")

        num_samples = 512 if sr == 16000 else 256
        if arr.shape[-1] != num_samples:
            raise ValueError(
                f"Expected {num_samples} samples at {sr} Hz, got {arr.shape[-1]}"
            )

        batch_size = arr.shape[0]
        context_size = 64 if sr == 16000 else 32

        if (
            not self._last_batch_size
            or self._last_sr != sr
            or self._last_batch_size != batch_size
        ):
            self.reset_states(batch_size)

        if self._context.size == 0:
            self._context = np.zeros((batch_size, context_size), dtype=np.float32)

        inp = np.concatenate([self._context, arr], axis=1).astype(np.float32, copy=False)
        ort_inputs = {
            "input": inp,
            "state": self._state,
            "sr": np.array(sr, dtype=np.int64),
        }
        out, state = self.session.run(None, ort_inputs)
        self._state = np.asarray(state, dtype=np.float32)
        self._context = inp[:, -context_size:]
        self._last_sr = sr
        self._last_batch_size = batch_size
        return float(np.asarray(out).item())
