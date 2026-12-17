"""Windows WASAPI loopback and microphone audio capture with Silero VAD."""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import deque
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from whisperlivekit.interpreter.vad_onnx import (
    OnnxVadWrapper,
    is_onnx_available,
    load_onnx_vad_session,
)

logger = logging.getLogger(__name__)

TARGET_SAMPLE_RATE = 16000
VAD_FRAME_SAMPLES = 512  # 32 ms at 16 kHz


def _design_lowpass_fir(cutoff_hz: float, sample_rate: int, num_taps: int = 31) -> np.ndarray:
    """Design a zero-dependency Hann-windowed sinc low-pass FIR kernel."""
    mid = (num_taps - 1) / 2.0
    n = np.arange(num_taps, dtype=np.float64) - mid
    fc = max(1e-4, min(0.49, float(cutoff_hz) / float(sample_rate)))
    h = 2.0 * fc * np.sinc(2.0 * fc * n)
    win = np.hanning(num_taps)
    h = h * win
    s = float(np.sum(h))
    if s > 0:
        h /= s
    return h.astype(np.float32)


def _design_highpass_fir(cutoff_hz: float, sample_rate: int, num_taps: int = 65) -> np.ndarray:
    """Design a spectral-inverted Hann-windowed high-pass FIR kernel (removes DC & hum)."""
    lp = _design_lowpass_fir(cutoff_hz, sample_rate, num_taps=num_taps).astype(np.float64)
    hp = -lp
    hp[(num_taps - 1) // 2] += 1.0
    return hp.astype(np.float32)


_HP_80_KERNEL = _design_highpass_fir(80.0, TARGET_SAMPLE_RATE, num_taps=65)


class _StatefulFir:
    """Continuous-state FIR filter using NumPy convolve (no scipy dependency)."""

    def __init__(self, kernel: np.ndarray) -> None:
        self._kernel = np.asarray(kernel, dtype=np.float32)
        self._pad_len = len(self._kernel) - 1
        self._tail = np.zeros(self._pad_len, dtype=np.float32)

    def reset(self) -> None:
        self._tail.fill(0.0)

    def process(self, chunk: np.ndarray) -> np.ndarray:
        x = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if len(x) == 0:
            return x
        buf = np.concatenate((self._tail, x))
        out = np.convolve(buf, self._kernel, mode="valid").astype(np.float32, copy=False)
        self._tail = buf[-self._pad_len :].copy()
        return out


class _StatefulResampler:
    """Pure-NumPy continuous multi-rate resampler with anti-alias FIR and phase state."""

    def __init__(self, native_sr: int, target_sr: int = TARGET_SAMPLE_RATE) -> None:
        self.native_sr = max(8000, int(native_sr))
        self.target_sr = int(target_sr)
        self._lp: Optional[_StatefulFir] = None
        if self.native_sr > self.target_sr:
            self._lp = _StatefulFir(
                _design_lowpass_fir(0.45 * self.target_sr, self.native_sr, num_taps=31)
            )
        self._exact_factor = (
            self.native_sr // self.target_sr if self.native_sr % self.target_sr == 0 else 0
        )
        self._decim_offset = 0
        self._step = self.native_sr / float(self.target_sr)
        self._phase = 0.0
        self._prev = np.zeros(0, dtype=np.float32)

    def reset(self) -> None:
        if self._lp is not None:
            self._lp.reset()
        self._decim_offset = 0
        self._phase = 0.0
        self._prev = np.zeros(0, dtype=np.float32)

    def process(self, chunk: np.ndarray) -> np.ndarray:
        x = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if len(x) == 0 or self.native_sr == self.target_sr:
            return x
        if self._lp is not None:
            x = self._lp.process(x)
        if self._exact_factor > 0:
            out = x[self._decim_offset :: self._exact_factor]
            self._decim_offset = (self._decim_offset - len(x)) % self._exact_factor
            return out.astype(np.float32, copy=False)

        buf = np.concatenate((self._prev, x)) if len(self._prev) > 0 else x
        m = len(buf)
        if m < 2:
            self._prev = buf.copy()
            return np.zeros(0, dtype=np.float32)
        if self._phase > (m - 1 - 1e-9):
            self._phase -= (m - 1)
            self._prev = buf[-1:].copy()
            return np.zeros(0, dtype=np.float32)

        count = int(math.floor((m - 1 - 1e-9 - self._phase) / self._step)) + 1
        positions = self._phase + self._step * np.arange(count, dtype=np.float64)
        out = np.interp(positions, np.arange(m, dtype=np.float64), buf).astype(np.float32)
        self._phase = float(self._phase + count * self._step - (m - 1))
        self._prev = buf[-1:].copy()
        return out


class _StreamingVoiceEnhancer:
    """Stateful 80 Hz high-pass filter + smooth AGC for streaming & non-streaming calls."""

    def __init__(self, sample_rate: int = TARGET_SAMPLE_RATE) -> None:
        kernel = (
            _HP_80_KERNEL
            if sample_rate == TARGET_SAMPLE_RATE
            else _design_highpass_fir(80.0, sample_rate, num_taps=65)
        )
        self._hp = _StatefulFir(kernel)
        self._gain = 1.0

    def reset(self) -> None:
        self._hp.reset()
        self._gain = 1.0

    def highpass(self, frame: np.ndarray) -> np.ndarray:
        return self._hp.process(frame)

    def apply_agc(self, hp_frame: np.ndarray) -> np.ndarray:
        if len(hp_frame) == 0:
            return hp_frame
        rms = float(np.sqrt(np.mean(hp_frame * hp_frame)))
        if rms > 0.0025:
            target = min(4.5, max(0.6, 0.075 / rms))
            alpha = 0.08 if target > self._gain else 0.25
            self._gain += alpha * (target - self._gain)
        return np.clip(hp_frame * self._gain, -0.98, 0.98).astype(np.float32, copy=False)


def _enhance_voip_audio(audio: np.ndarray) -> np.ndarray:
    """Apply 80 Hz pure-NumPy high-pass filter and gentle RMS normalization for web/VoIP calls."""
    if len(audio) == 0:
        return audio
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    cleaned = np.convolve(x, _HP_80_KERNEL, mode="same").astype(np.float32, copy=False)
    rms = float(np.sqrt(np.mean(cleaned * cleaned)))
    if rms > 0.003:
        gain = min(6.0, max(0.5, 0.08 / rms))
        cleaned = np.clip(cleaned * gain, -0.98, 0.98).astype(np.float32, copy=False)
    return cleaned


def list_audio_devices() -> Dict[str, Any]:
    """Return available Windows WASAPI loopback outputs and microphones."""
    try:
        import pyaudiowpatch as pa
    except ImportError as exc:
        raise RuntimeError(
            "pyaudiowpatch no está instalado. Ejecuta instalar_interprete.bat para instalarlo."
        ) from exc

    p = pa.PyAudio()
    loopback_devices: List[Dict[str, Any]] = []
    mic_devices: List[Dict[str, Any]] = []
    default_loopback_id: Optional[int] = None
    default_mic_id: Optional[int] = None

    try:
        try:
            wasapi = p.get_host_api_info_by_type(pa.paWASAPI)
            wasapi_index = wasapi["index"]
            default_out_idx = wasapi.get("defaultOutputDevice", -1)
            default_in_idx = wasapi.get("defaultInputDevice", -1)
        except Exception:
            wasapi_index = None
            default_out_idx = -1
            default_in_idx = -1

        default_out_name = ""
        if default_out_idx is not None and default_out_idx >= 0:
            try:
                default_out_name = p.get_device_info_by_index(default_out_idx).get("name", "")
            except Exception:
                default_out_name = ""

        for idx in range(p.get_device_count()):
            try:
                info = p.get_device_info_by_index(idx)
            except Exception:
                continue

            if wasapi_index is not None and info.get("hostApi") != wasapi_index:
                continue

            if info.get("isLoopbackDevice"):
                name = info.get("name", f"Loopback {idx}")
                loopback_devices.append({
                    "id": idx,
                    "name": name,
                    "sample_rate": int(info.get("defaultSampleRate", 48000)),
                    "channels": int(info.get("maxInputChannels", 2)),
                })
                if default_out_name and default_out_name in name:
                    default_loopback_id = idx
            elif info.get("maxInputChannels", 0) > 0:
                name = info.get("name", f"Mic {idx}")
                mic_devices.append({
                    "id": idx,
                    "name": name,
                    "sample_rate": int(info.get("defaultSampleRate", 48000)),
                    "channels": int(info.get("maxInputChannels", 1)),
                })
                if idx == default_in_idx:
                    default_mic_id = idx

        if default_loopback_id is None and loopback_devices:
            default_loopback_id = loopback_devices[0]["id"]
        if default_mic_id is None and mic_devices:
            default_mic_id = mic_devices[0]["id"]

        return {
            "loopback": loopback_devices,
            "microphones": mic_devices,
            "default_loopback": default_loopback_id,
            "default_microphone": default_mic_id,
        }
    finally:
        p.terminate()


class _ChannelPipeline:
    """Per-channel resampler, Silero VAD segmenter, and utterance buffer."""

    def __init__(
        self,
        source_tag: str,
        device_index: int,
        sample_rate: int,
        channels: int,
        vad_session: Optional[Any],
        silence_ms: int,
        interim_interval_s: float,
        max_utterance_s: float,
        on_utterance: Callable[[str, np.ndarray, bool], None],
        on_level: Callable[[str, float], None],
        on_stream_chunk: Optional[Callable[[str, np.ndarray, bool], None]] = None,
    ) -> None:
        self.source_tag = source_tag
        self.device_index = device_index
        self.native_sr = max(8000, int(sample_rate))
        self.channels = max(1, int(channels))
        self.silence_s = max(0.3, silence_ms / 1000.0)
        self.interim_interval_s = interim_interval_s
        self.max_utterance_s = max_utterance_s
        self.on_utterance = on_utterance
        self.on_level = on_level
        self.on_stream_chunk = on_stream_chunk

        self._vad = OnnxVadWrapper(vad_session) if vad_session is not None else None
        self._raw_queue: deque[np.ndarray] = deque(maxlen=400)
        self._pending_16k = np.zeros(0, dtype=np.float32)

        # Keep ~480 ms (15 frames) of pre-roll so word onsets aren't clipped
        self._preroll: deque[np.ndarray] = deque(maxlen=15)
        self._speech_frames: List[np.ndarray] = []
        self._stream_frames: List[np.ndarray] = []
        self._stream_samples = 0
        self._stream_turn_samples = 0
        self._in_speech = False
        self._last_speech_time = 0.0
        self._speech_start_time = 0.0
        self._last_interim_time = 0.0
        self._last_level_time = 0.0
        self._peak_rms = 0.0

        self._resampler = _StatefulResampler(self.native_sr, TARGET_SAMPLE_RATE)
        self._enhancer = _StreamingVoiceEnhancer(TARGET_SAMPLE_RATE)
        self.stream: Any = None

    def update_silence_ms(self, silence_ms: int) -> None:
        self.silence_s = max(0.3, silence_ms / 1000.0)

    def py_callback(self, in_data, frame_count, time_info, status_flags):
        import pyaudiowpatch as pa

        if in_data:
            audio = np.frombuffer(in_data, dtype=np.float32)
            if self.channels > 1:
                usable = (len(audio) // self.channels) * self.channels
                if usable > 0:
                    audio = audio[:usable].reshape(-1, self.channels).mean(axis=1)
                else:
                    audio = np.zeros(0, dtype=np.float32)
            if len(audio) > 0:
                self._raw_queue.append(audio)
        return (None, pa.paContinue)

    def _resample_to_16k(self, chunk: np.ndarray) -> np.ndarray:
        return self._resampler.process(chunk)

    def _is_speech(self, frame_512: np.ndarray) -> bool:
        rms = float(np.sqrt(np.mean(frame_512 * frame_512)))
        if rms > self._peak_rms:
            self._peak_rms = rms
        streaming = self.on_stream_chunk is not None
        min_rms = (0.0016 if self._in_speech else 0.0022) if streaming else 0.0025
        vad_thresh = (0.24 if self._in_speech else 0.36) if streaming else 0.42
        fallback_rms = 0.011 if streaming else 0.012
        if rms < min_rms:
            # Skip ONNX inference on near-zero digital silence
            return False
        if self._vad is not None:
            try:
                prob = float(self._vad(frame_512, TARGET_SAMPLE_RATE))
                return prob >= vad_thresh
            except Exception:
                pass
        return rms >= fallback_rms

    def _flush_stream_chunk(self, is_turn_end: bool) -> None:
        if self.on_stream_chunk is None:
            return
        if self._stream_frames:
            audio = np.concatenate(self._stream_frames).astype(np.float32, copy=False)
            self._stream_frames.clear()
            self._stream_samples = 0
        else:
            audio = np.zeros(0, dtype=np.float32)

        if is_turn_end:
            self._in_speech = False
            self._stream_turn_samples = 0
            if self._vad is not None:
                self._vad.reset_states()
            self.on_stream_chunk(self.source_tag, audio, True)
        elif len(audio) > 0:
            self.on_stream_chunk(self.source_tag, audio, False)

    def _flush_utterance(self, is_final: bool) -> None:
        if not self._speech_frames:
            return
        audio = np.concatenate(self._speech_frames)
        duration = len(audio) / TARGET_SAMPLE_RATE
        if is_final:
            self._speech_frames.clear()
            self._in_speech = False
            if self._vad is not None:
                self._vad.reset_states()
            if duration >= 0.30:
                self.on_utterance(self.source_tag, _enhance_voip_audio(audio), True)
        else:
            if duration >= 0.45:
                self.on_utterance(self.source_tag, _enhance_voip_audio(audio), False)

    def tick(self, now: float) -> None:
        # Drain raw queue
        chunks: List[np.ndarray] = []
        while self._raw_queue:
            chunks.append(self._raw_queue.popleft())

        if chunks:
            mono = np.concatenate(chunks)
            resampled = self._resample_to_16k(mono)
            if len(self._pending_16k) > 0:
                self._pending_16k = np.concatenate([self._pending_16k, resampled])
            else:
                self._pending_16k = resampled

        offset = 0
        total = len(self._pending_16k)
        streaming = self.on_stream_chunk is not None
        while offset + VAD_FRAME_SAMPLES <= total:
            raw_frame = self._pending_16k[offset : offset + VAD_FRAME_SAMPLES]
            offset += VAD_FRAME_SAMPLES

            hp_frame = self._enhancer.highpass(raw_frame)
            speech = self._is_speech(hp_frame)
            frame = self._enhancer.apply_agc(hp_frame) if (streaming and (speech or self._in_speech)) else hp_frame
            if streaming:
                if speech:
                    if not self._in_speech:
                        self._in_speech = True
                        self._speech_start_time = now
                        self._stream_frames = [self._enhancer.apply_agc(f) for f in self._preroll]
                        self._stream_samples = sum(len(f) for f in self._stream_frames)
                        self._stream_turn_samples = self._stream_samples
                        self._preroll.clear()
                    self._stream_frames.append(frame)
                    self._stream_samples += len(frame)
                    self._stream_turn_samples += len(frame)
                    self._last_speech_time = now
                else:
                    if self._in_speech:
                        self._stream_frames.append(frame)
                        self._stream_samples += len(frame)
                        self._stream_turn_samples += len(frame)
                        soft_silence = (
                            max(0.35, min(0.45, self.silence_s * 0.55))
                            if self._stream_turn_samples >= 112000
                            else self.silence_s
                        )
                        if (now - self._last_speech_time) >= soft_silence:
                            self._flush_stream_chunk(is_turn_end=True)
                    else:
                        self._preroll.append(hp_frame)

                if self._in_speech and self._stream_turn_samples >= 224000:  # 14s hard rollover
                    self._flush_stream_chunk(is_turn_end=True)
                elif self._in_speech and self._stream_samples >= 1024:  # ~64 ms real-time chunks
                    self._flush_stream_chunk(is_turn_end=False)
            else:
                if speech:
                    if not self._in_speech:
                        self._in_speech = True
                        self._speech_start_time = now
                        self._last_interim_time = now
                        self._speech_frames = list(self._preroll)
                    self._speech_frames.append(frame)
                    self._last_speech_time = now
                else:
                    if self._in_speech:
                        self._speech_frames.append(frame)
                        if (now - self._last_speech_time) >= self.silence_s:
                            self._flush_utterance(is_final=True)
                    else:
                        self._preroll.append(frame)

                if self._in_speech:
                    utterance_len_s = len(self._speech_frames) * (VAD_FRAME_SAMPLES / TARGET_SAMPLE_RATE)
                    if utterance_len_s >= self.max_utterance_s:
                        self._flush_utterance(is_final=True)
                    elif (now - self._last_interim_time) >= self.interim_interval_s:
                        self._last_interim_time = now
                        self._flush_utterance(is_final=False)

        if offset > 0:
            self._pending_16k = self._pending_16k[offset:].copy()

        # Critical for Windows WASAPI loopback: when remote audio stops completely,
        # Windows stops calling py_callback, so check wall-clock silence here.
        if self._in_speech and (now - self._last_speech_time) >= self.silence_s:
            if streaming:
                self._flush_stream_chunk(is_turn_end=True)
            else:
                self._flush_utterance(is_final=True)

        if (now - self._last_level_time) >= 0.1:
            self._last_level_time = now
            self.on_level(self.source_tag, min(1.0, self._peak_rms * 8.0))
            self._peak_rms = 0.0

    def reset(self) -> None:
        self._raw_queue.clear()
        self._pending_16k = np.zeros(0, dtype=np.float32)
        self._preroll.clear()
        self._speech_frames.clear()
        self._stream_frames.clear()
        self._stream_samples = 0
        self._stream_turn_samples = 0
        self._in_speech = False
        self._resampler.reset()
        self._enhancer.reset()
        if self._vad is not None:
            self._vad.reset_states()


class AudioCaptureManager:
    """Manages one or two Windows audio streams (system loopback and/or microphone)."""

    def __init__(
        self,
        on_utterance: Callable[[str, np.ndarray, bool], None],
        on_level: Callable[[str, float], None],
        on_error: Callable[[str], None],
        on_stream_chunk: Optional[Callable[[str, np.ndarray, bool], None]] = None,
        on_status: Optional[Callable[[str, str], None]] = None,
    ) -> None:
        self._on_utterance = on_utterance
        self._on_level = on_level
        self._on_error = on_error
        self._on_stream_chunk = on_stream_chunk
        self._on_status = on_status

        self._lock = threading.Lock()
        self._running = False
        self._pa: Any = None
        self._channels: List[_ChannelPipeline] = []
        self._worker: Optional[threading.Thread] = None
        self._vad_session = load_onnx_vad_session(opset_version=15) if is_onnx_available() else None
        self._start_params: Optional[tuple[str, Optional[int], Optional[int], int, bool]] = None
        self._active_device_names: Dict[str, str] = {}

    @property
    def is_running(self) -> bool:
        return self._running

    def update_silence_ms(self, silence_ms: int) -> None:
        with self._lock:
            for ch in self._channels:
                ch.update_silence_ms(silence_ms)

    def _open_streams(
        self,
        source_mode: str,
        loopback_id: Optional[int],
        mic_id: Optional[int],
        silence_ms: int,
        stream_mode: bool,
    ) -> None:
        import pyaudiowpatch as pa

        devices = list_audio_devices()
        lb_map = {d["id"]: d for d in devices["loopback"]}
        mic_map = {d["id"]: d for d in devices["microphones"]}

        targets: List[tuple[str, Dict[str, Any]]] = []
        if source_mode in ("system", "both"):
            chosen_lb = loopback_id if loopback_id in lb_map else devices["default_loopback"]
            if chosen_lb is None or chosen_lb not in lb_map:
                raise RuntimeError("No se encontró un dispositivo de audio del sistema (WASAPI Loopback).")
            targets.append(("call", lb_map[chosen_lb]))

        if source_mode in ("mic", "both"):
            chosen_mic = mic_id if mic_id in mic_map else devices["default_microphone"]
            if chosen_mic is None or chosen_mic not in mic_map:
                raise RuntimeError("No se encontró un micrófono disponible.")
            targets.append(("mic", mic_map[chosen_mic]))

        if not targets:
            raise ValueError(f"Fuente de audio inválida: {source_mode}")

        with self._lock:
            self._cleanup_locked()
            self._pa = pa.PyAudio()
            self._channels = []
            self._active_device_names = {}
            try:
                for tag, dev in targets:
                    ch = _ChannelPipeline(
                        source_tag=tag,
                        device_index=dev["id"],
                        sample_rate=dev["sample_rate"],
                        channels=min(2, max(1, dev["channels"])),
                        vad_session=self._vad_session,
                        silence_ms=silence_ms,
                        interim_interval_s=0.80,
                        max_utterance_s=8.0,
                        on_utterance=self._on_utterance,
                        on_level=self._on_level,
                        on_stream_chunk=self._on_stream_chunk if stream_mode else None,
                    )
                    frames_per_buf = max(256, int(ch.native_sr * 0.04))
                    ch.stream = self._pa.open(
                        format=pa.paFloat32,
                        channels=ch.channels,
                        rate=ch.native_sr,
                        input=True,
                        input_device_index=ch.device_index,
                        frames_per_buffer=frames_per_buf,
                        stream_callback=ch.py_callback,
                    )
                    ch.stream.start_stream()
                    self._channels.append(ch)
                    self._active_device_names[tag] = dev["name"]
            except Exception:
                self._cleanup_locked()
                raise

    def start(
        self,
        source_mode: str,
        loopback_id: Optional[int],
        mic_id: Optional[int],
        silence_ms: int = 480,
        stream_mode: bool = False,
    ) -> None:
        self.stop()
        self._start_params = (source_mode, loopback_id, mic_id, silence_ms, stream_mode)
        self._open_streams(source_mode, loopback_id, mic_id, silence_ms, stream_mode)
        with self._lock:
            self._running = True
            self._worker = threading.Thread(target=self._run_loop, name="wlk-audio-vad", daemon=True)
            self._worker.start()

    def _default_device_changed(self) -> bool:
        params = self._start_params
        if params is None:
            return False
        source_mode, loopback_id, mic_id, _, _ = params
        if not ((source_mode in ("system", "both") and loopback_id is None) or (source_mode in ("mic", "both") and mic_id is None)):
            return False
        try:
            devices = list_audio_devices()
        except Exception:
            return False
        if source_mode in ("system", "both") and loopback_id is None:
            lb_map = {d["id"]: d["name"] for d in devices.get("loopback", [])}
            def_lb = devices.get("default_loopback")
            if def_lb in lb_map and lb_map[def_lb] != self._active_device_names.get("call"):
                return True
        if source_mode in ("mic", "both") and mic_id is None:
            mic_map = {d["id"]: d["name"] for d in devices.get("microphones", [])}
            def_mic = devices.get("default_microphone")
            if def_mic in mic_map and mic_map[def_mic] != self._active_device_names.get("mic"):
                return True
        return False

    def _attempt_reconnect(self, reason: str) -> bool:
        params = self._start_params
        if params is None or not self._running:
            return False
        logger.warning("Reintentando captura WASAPI: %s", reason)
        if self._on_status:
            self._on_status("loading", "Dispositivo de audio cambiado — reconectando...")
        source_mode, loopback_id, mic_id, silence_ms, stream_mode = params
        for delay in (0.4, 1.2, 2.0):
            if not self._running:
                return False
            time.sleep(delay)
            try:
                self._open_streams(source_mode, loopback_id, mic_id, silence_ms, stream_mode)
                if self._on_status and self._running:
                    self._on_status("listening", "Escuchando conversación en tiempo real...")
                logger.info("Captura WASAPI reconectada (%s)", ", ".join(self._active_device_names.values()))
                return True
            except Exception as exc:
                logger.debug("Reintento WASAPI fallido: %s", exc)
        return False

    def _run_loop(self) -> None:
        last_dev_probe = time.monotonic()
        try:
            while self._running:
                now = time.monotonic()
                with self._lock:
                    channels = list(self._channels)
                stream_lost = False
                for ch in channels:
                    try:
                        if ch.stream is not None and not ch.stream.is_active():
                            stream_lost = True
                            break
                    except Exception:
                        stream_lost = True
                        break
                    ch.tick(now)

                if stream_lost:
                    if not self._attempt_reconnect("stream WASAPI detenido"):
                        if self._running:
                            self._running = False
                            self._on_error("Se perdió la conexión con el dispositivo de audio.")
                        break
                    last_dev_probe = time.monotonic()
                    continue

                if (now - last_dev_probe) >= 4.0 and all(not ch._in_speech for ch in channels):
                    last_dev_probe = now
                    if self._default_device_changed():
                        self._attempt_reconnect("cambio de dispositivo predeterminado")
                time.sleep(0.03)
        except Exception as exc:
            logger.exception("Error en el bucle de captura de audio")
            if self._running:
                self._running = False
                self._on_error(f"Error de captura de audio: {exc}")

    def _cleanup_locked(self) -> None:
        for ch in self._channels:
            if ch.stream is not None:
                try:
                    ch.stream.stop_stream()
                except Exception:
                    pass
                try:
                    ch.stream.close()
                except Exception:
                    pass
                ch.stream = None
            ch.reset()
        self._channels.clear()
        if self._pa is not None:
            try:
                self._pa.terminate()
            except Exception:
                pass
            self._pa = None

    def stop(self) -> None:
        self._running = False
        worker = self._worker
        if worker is not None and worker.is_alive() and worker is not threading.current_thread():
            worker.join(timeout=1.5)
        self._worker = None
        with self._lock:
            self._cleanup_locked()
