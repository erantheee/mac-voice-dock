"""On-device ONNX RVC v2 streaming inference engine for Khadas Edge2.

Runs:
  16kHz wav -> Swift F0 (pitch + nsff0) + ContentVec (768d feats) -> RVC Synthesizer (.onnx) -> SOLA overlap-add
"""

from __future__ import annotations

import math
import time
from typing import Optional

import numpy as np
import onnxruntime as ort


class OnnxRvcEngine:
    """Streaming block-wise RVC v2 inference using ONNXRuntime on RK3588S A76 cores."""

    def __init__(
        self,
        contentvec_onnx: str,
        swift_onnx: str,
        rvc_onnx: str,
        target_sr: int = 48000,
        hop_ms: int = 80,
        ctx_ms: int = 160,
        threads: int = 4,
    ) -> None:
        self.target_sr = target_sr
        self.hop_16k = int(16000 * hop_ms / 1000)
        self.ctx_16k = int(16000 * ctx_ms / 1000)
        self.win_16k = self.hop_16k + self.ctx_16k
        self.hop_tgt = int(target_sr * hop_ms / 1000)
        self.sola_len = min(self.hop_tgt // 2, int(0.015 * target_sr))

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.cv_sess = ort.InferenceSession(contentvec_onnx, sess_options=so, providers=["CPUExecutionProvider"])
        self.f0_sess = ort.InferenceSession(swift_onnx, sess_options=so, providers=["CPUExecutionProvider"])
        self.rvc_sess = ort.InferenceSession(rvc_onnx, sess_options=so, providers=["CPUExecutionProvider"])

        self.cv_in = self.cv_sess.get_inputs()[0].name
        self._wav_16k_ring = np.zeros(self.win_16k, dtype=np.float32)
        self._sola_tail = np.zeros(self.sola_len, dtype=np.float32)
        self.last_infer_ms = 0.0

    @staticmethod
    def _hz_to_mel_coarse(f0: np.ndarray) -> np.ndarray:
        f0_mel = 1127.0 * np.log(1.0 + f0 / 700.0)
        f0_mel_min = 1127.0 * math.log(1.0 + 50.0 / 700.0)
        f0_mel_max = 1127.0 * math.log(1.0 + 1100.0 / 700.0)
        voiced = f0 > 1.0
        out = np.ones_like(f0, dtype=np.int64)
        scaled = (f0_mel[voiced] - f0_mel_min) * 254.0 / (f0_mel_max - f0_mel_min) + 1.0
        out[voiced] = np.clip(np.rint(scaled), 1, 255).astype(np.int64)
        return out

    def convert_hop_16k(self, hop_16k: np.ndarray, pitch_shift_st: float = 0.0) -> np.ndarray:
        t0 = time.perf_counter()
        n = len(hop_16k)
        self._wav_16k_ring = np.roll(self._wav_16k_ring, -n)
        self._wav_16k_ring[-n:] = hop_16k

        # 1. ContentVec features: [1, T_cv, 768] @ 50Hz
        feats = self.cv_sess.run(None, {self.cv_in: self._wav_16k_ring[None, :]})[0]
        # RVC expects 2x upsampled phone frames (100Hz = 10ms/frame)
        phone = np.repeat(feats, 2, axis=1).astype(np.float32)
        t_frames = phone.shape[1]

        # 2. Swift F0 pitch tracking
        f0_raw, conf = self.f0_sess.run(
            None,
            {
                "audio": self._wav_16k_ring[None, :],
                "fmin": np.array(50.0, dtype=np.float32),
                "fmax": np.array(900.0, dtype=np.float32),
            },
        )
        f0_1d = f0_raw[0].astype(np.float32)
        conf_1d = conf[0].astype(np.float32)
        f0_1d[conf_1d < 0.35] = 0.0
        if abs(pitch_shift_st) > 0.05:
            f0_1d = f0_1d * (2.0 ** (pitch_shift_st / 12.0))

        # Resample F0 to match t_frames exactly
        f0_interp = np.interp(
            np.linspace(0, max(1, len(f0_1d) - 1), t_frames),
            np.arange(len(f0_1d)),
            f0_1d,
        ).astype(np.float32)

        pitch = self._hz_to_mel_coarse(f0_interp)[None, :]
        nsff0 = f0_interp[None, :]

        # 3. RVC Synthesizer inference
        out_wav = self.rvc_sess.run(
            None,
            {
                "phone": phone,
                "phone_lengths": np.array([t_frames], dtype=np.int64),
                "sid": np.array([0], dtype=np.int64),
                "rate": np.array([1.0], dtype=np.float32),
                "pitch": pitch,
                "nsff0": nsff0,
            },
        )[0].reshape(-1)

        # Slice final hop + SOLA crossfade
        hop_out = out_wav[-self.hop_tgt :].astype(np.float32)
        fade = np.linspace(0.0, 1.0, self.sola_len, dtype=np.float32)
        hop_out[: self.sola_len] = self._sola_tail * (1.0 - fade) + hop_out[: self.sola_len] * fade
        self._sola_tail = out_wav[-self.sola_len :].copy()

        self.last_infer_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return hop_out
