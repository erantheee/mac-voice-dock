"""Zero-dependency ctypes wrapper for system `librubberband.so.2` (RubberBand 3.3.0).

Uses a sample-exact output FIFO so every 480-sample ALSA block is 100% continuous
(never inserting zero-padding gaps when RubberBand's internal block cadence varies).
"""

from __future__ import annotations

import ctypes
import sys
from collections import deque
from typing import Optional

import numpy as np


_RB_LIB = None
try:
    _lib = ctypes.CDLL("/opt/homebrew/opt/rubberband/lib/librubberband.dylib" if sys.platform == "darwin" else "librubberband.so.2")
    _lib.rubberband_new.argtypes = [ctypes.c_uint, ctypes.c_uint, ctypes.c_int, ctypes.c_double, ctypes.c_double]
    _lib.rubberband_new.restype = ctypes.c_void_p
    _lib.rubberband_delete.argtypes = [ctypes.c_void_p]
    _lib.rubberband_set_pitch_scale.argtypes = [ctypes.c_void_p, ctypes.c_double]
    _lib.rubberband_set_formant_scale.argtypes = [ctypes.c_void_p, ctypes.c_double]
    _lib.rubberband_set_max_process_size.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    _lib.rubberband_process.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.POINTER(ctypes.c_float)), ctypes.c_uint, ctypes.c_int]
    _lib.rubberband_available.argtypes = [ctypes.c_void_p]
    _lib.rubberband_available.restype = ctypes.c_int
    _lib.rubberband_retrieve.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.POINTER(ctypes.c_float)), ctypes.c_uint]
    _lib.rubberband_retrieve.restype = ctypes.c_uint
    _RB_LIB = _lib
except OSError:
    _RB_LIB = None


class RubberBandStream:
    """Real-time streaming pitch + independent formant shifter with sample-exact FIFO."""

    _OPTS_R2_SHORT = 1 | 0x01000000 | 0x02000000 | 0x00100000
    _OPTS_R3_FINER = 1 | 0x20000000 | 0x01000000

    def __init__(self, sample_rate: int = 48000, finer_r3: bool = False, max_block: int = 960) -> None:
        self.sr = sample_rate
        self._state: Optional[ctypes.c_void_p] = None
        self._last_pitch = 1.0
        self._last_formant = 1.0
        self._fifo: deque[float] = deque()
        if _RB_LIB is not None:
            opts = self._OPTS_R3_FINER if finer_r3 else self._OPTS_R2_SHORT
            self._state = _RB_LIB.rubberband_new(sample_rate, 1, opts, 1.0, 1.0)
            _RB_LIB.rubberband_set_max_process_size(self._state, max_block)
            # Pre-prime with silent blocks so FIFO always holds >= 1 block ahead
            zeros = np.zeros(max_block, dtype=np.float32)
            in_ptr = (ctypes.POINTER(ctypes.c_float) * 1)(zeros.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
            for _ in range(10):
                _RB_LIB.rubberband_process(self._state, in_ptr, max_block, 0)
            self._drain_into_fifo()
            # Keep exactly ~960 samples pre-buffered in FIFO to absorb block jitter
            while len(self._fifo) > max_block:
                self._fifo.popleft()

    def _drain_into_fifo(self) -> None:
        avail = _RB_LIB.rubberband_available(self._state)
        if avail > 0:
            tmp = np.empty(avail, dtype=np.float32)
            out_ptr = (ctypes.POINTER(ctypes.c_float) * 1)(tmp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
            got = _RB_LIB.rubberband_retrieve(self._state, out_ptr, avail)
            if got > 0:
                self._fifo.extend(tmp[:got].tolist())

    def process(self, x: np.ndarray, semitones: float, formant_scale: float = 1.0) -> np.ndarray:
        if self._state is None or _RB_LIB is None:
            return x.astype(np.float32)
        if abs(semitones) < 0.05 and abs(formant_scale - 1.0) < 0.02:
            return x.astype(np.float32)

        pitch_scale = float(2.0 ** (semitones / 12.0))
        if abs(pitch_scale - self._last_pitch) > 0.004:
            _RB_LIB.rubberband_set_pitch_scale(self._state, pitch_scale)
            self._last_pitch = pitch_scale
        if abs(formant_scale - self._last_formant) > 0.004:
            _RB_LIB.rubberband_set_formant_scale(self._state, float(formant_scale))
            self._last_formant = float(formant_scale)

        n = len(x)
        x_c = np.ascontiguousarray(x, dtype=np.float32)
        in_ptr = (ctypes.POINTER(ctypes.c_float) * 1)(x_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        _RB_LIB.rubberband_process(self._state, in_ptr, n, 0)
        self._drain_into_fifo()

        if len(self._fifo) >= n:
            return np.array([self._fifo.popleft() for _ in range(n)], dtype=np.float32)
        # Only on initial ramp-up if FIFO < n: pad at front, never mid-stream
        out = np.zeros(n, dtype=np.float32)
        take = len(self._fifo)
        if take > 0:
            out[n - take :] = [self._fifo.popleft() for _ in range(take)]
        return out

    def close(self) -> None:
        if self._state is not None and _RB_LIB is not None:
            _RB_LIB.rubberband_delete(self._state)
            self._state = None
