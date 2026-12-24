"""Zero-dependency ctypes ALSA full-duplex PCM engine for Khadas Edge2.

Uses `libasound.so.2` directly so no external PyAudio/PortAudio wheel is needed.
Runs capture (`plughw:2,0` or USB dynamic mic) -> block callback -> playback
(`plughw:3,0` USB-C headphones) at 48kHz with ~10ms period size.
"""

from __future__ import annotations

import ctypes
import threading
import time
from typing import Callable, Optional

import numpy as np


_SND_PCM_STREAM_PLAYBACK = 0
_SND_PCM_STREAM_CAPTURE = 1
_SND_PCM_FORMAT_S16_LE = 2
_SND_PCM_ACCESS_RW_INTERLEAVED = 3


class AlsaDuplexRunner:
    """Blocking ALSA read/write audio loop on a dedicated high-priority thread."""

    def __init__(
        self,
        capture_hw: str,
        playback_hw: str,
        process_cb: Callable[[np.ndarray], np.ndarray],
        sample_rate: int = 48000,
        block_frames: int = 480,  # 10 ms @ 48 kHz
        in_channels: int = 2,
        out_channels: int = 2,
    ) -> None:
        self.capture_hw = capture_hw
        self.playback_hw = playback_hw
        self.process_cb = process_cb
        self.sample_rate = sample_rate
        self.block_frames = block_frames
        self.in_channels = in_channels
        self.out_channels = out_channels

        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.running = False
        self.last_error = ""
        self.in_peak_db = -100.0
        self.out_peak_db = -100.0
        self.loop_ms = 0.0

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="alsa-duplex", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
        self.running = False

    def _run(self) -> None:
        asound = ctypes.CDLL("libasound.so.2")
        asound.snd_strerror.argtypes = [ctypes.c_int]
        asound.snd_strerror.restype = ctypes.c_char_p
        asound.snd_pcm_open.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        asound.snd_pcm_open.restype = ctypes.c_int
        asound.snd_pcm_close.argtypes = [ctypes.c_void_p]
        asound.snd_pcm_close.restype = ctypes.c_int
        asound.snd_pcm_set_params.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_uint, ctypes.c_uint, ctypes.c_int, ctypes.c_uint]
        asound.snd_pcm_set_params.restype = ctypes.c_int
        asound.snd_pcm_prepare.argtypes = [ctypes.c_void_p]
        asound.snd_pcm_prepare.restype = ctypes.c_int
        asound.snd_pcm_start.argtypes = [ctypes.c_void_p]
        asound.snd_pcm_start.restype = ctypes.c_int
        asound.snd_pcm_recover.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        asound.snd_pcm_recover.restype = ctypes.c_int
        asound.snd_pcm_readi.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
        asound.snd_pcm_readi.restype = ctypes.c_long
        asound.snd_pcm_writei.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
        asound.snd_pcm_writei.restype = ctypes.c_long

        cap_handle = ctypes.c_void_p()
        play_handle = ctypes.c_void_p()

        def _chk(rc: int, msg: str) -> None:
            if rc < 0:
                err = asound.snd_strerror(rc).decode("utf-8", errors="replace")
                raise RuntimeError(f"{msg}: {err} ({rc})")

        try:
            _chk(
                asound.snd_pcm_open(
                    ctypes.byref(cap_handle),
                    self.capture_hw.encode("utf-8"),
                    _SND_PCM_STREAM_CAPTURE,
                    0,
                ),
                f"open capture {self.capture_hw}",
            )
            _chk(
                asound.snd_pcm_open(
                    ctypes.byref(play_handle),
                    self.playback_hw.encode("utf-8"),
                    _SND_PCM_STREAM_PLAYBACK,
                    0,
                ),
                f"open playback {self.playback_hw}",
            )

            # 40ms ALSA ring buffer (~10ms periods) for glitch-free Rockchip PDM + USB-C DAC
            latency_us = 40000
            _chk(
                asound.snd_pcm_set_params(
                    cap_handle,
                    _SND_PCM_FORMAT_S16_LE,
                    _SND_PCM_ACCESS_RW_INTERLEAVED,
                    self.in_channels,
                    self.sample_rate,
                    1,
                    latency_us,
                ),
                "set capture params",
            )
            _chk(
                asound.snd_pcm_set_params(
                    play_handle,
                    _SND_PCM_FORMAT_S16_LE,
                    _SND_PCM_ACCESS_RW_INTERLEAVED,
                    self.out_channels,
                    self.sample_rate,
                    1,
                    latency_us,
                ),
                "set playback params",
            )
            _chk(asound.snd_pcm_prepare(cap_handle), "prepare capture")
            _chk(asound.snd_pcm_prepare(play_handle), "prepare playback")
            _chk(asound.snd_pcm_start(cap_handle), "start capture")

            in_buf = np.empty((self.block_frames, self.in_channels), dtype=np.int16)
            out_buf = np.empty((self.block_frames, self.out_channels), dtype=np.int16)

            # Pre-fill 2 silent playback periods to avoid initial underrun
            silence = np.zeros_like(out_buf)
            for _ in range(2):
                asound.snd_pcm_writei(play_handle, silence.ctypes.data, self.block_frames)

            self.running = True
            self.last_error = ""

            while not self._stop.is_set():
                r = asound.snd_pcm_readi(cap_handle, in_buf.ctypes.data, self.block_frames)
                if r < 0:
                    rec = asound.snd_pcm_recover(cap_handle, int(r), 1)
                    if rec < 0:
                        _chk(rec, "recover capture")
                    asound.snd_pcm_start(cap_handle)
                    continue
                if r == 0:
                    continue

                t0 = time.perf_counter()
                mono = in_buf[:r].astype(np.float32).mean(axis=1) / 32768.0
                pk_in = float(np.max(np.abs(mono))) if len(mono) else 0.0
                self.in_peak_db = round(20.0 * np.log10(max(pk_in, 1e-6)), 1)

                processed = self.process_cb(mono)
                pk_out = float(np.max(np.abs(processed))) if len(processed) else 0.0
                self.out_peak_db = round(20.0 * np.log10(max(pk_out, 1e-6)), 1)

                pcm16 = np.clip(processed * 32767.0, -32767.0, 32767.0).astype(np.int16)
                for ch in range(self.out_channels):
                    out_buf[:r, ch] = pcm16

                w = asound.snd_pcm_writei(play_handle, out_buf[:r].ctypes.data, r)
                if w < 0:
                    rec = asound.snd_pcm_recover(play_handle, int(w), 1)
                    if rec < 0:
                        _chk(rec, "recover playback")

                self.loop_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        except Exception as exc:
            self.last_error = str(exc)
            self.running = False
        finally:
            if cap_handle:
                asound.snd_pcm_close(cap_handle)
            if play_handle:
                asound.snd_pcm_close(play_handle)
            self.running = False
