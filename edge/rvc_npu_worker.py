"""Asynchronous non-blocking multi-slot RK3588 NPU RVC engine for Khadas Edge2.

Key latency & audio stability architecture:
- Dedicated feature-extraction thread pinned to RK3588 A76 big cores ({4, 5, 6, 7})
  running ContentVec INT8 (4 intra-op threads) + Swift F0 (1 intra-op thread) sequentially
  without big.LITTLE A55 straggler stalls.
- Pipelined 3-core RKNNLite NPU thread (`NPU_CORE_0_1_2`) executing the previous hop's
  HiFi-GANNSF synthesizer concurrently with the current hop's ContentVec+Swift (~80ms/hop).
- Multi-slot preloaded RKNN models (`frost_deathlord`, `goblin`, `custom_forged`, etc.)
  with thread-affine hot-reload (`register_slot_model`) and zero-underrun 110ms hop FIFO.
"""

from __future__ import annotations

import math
import os
import queue
import threading
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Dict, Optional, Tuple

import numpy as np
import onnxruntime as ort

try:
    from scipy.signal import resample_poly as _resample_poly
except Exception:
    _resample_poly = None


class NpuRvcWorker:
    """Multi-slot real-time RVC inference worker backed by RKNNLite NPU + A76-pinned ONNX."""

    def __init__(
        self,
        contentvec_onnx: str,
        swift_onnx: str,
        rknn_path: Optional[str] = None,
        slot_models: Optional[Dict[str, Tuple[str, int]]] = None,
        hop_ms: int = 110,
        model_sr: int = 32000,
        target_sr: int = 48000,
    ) -> None:
        from rknnlite.api import RKNNLite  # noqa: F401

        self._cv_path = contentvec_onnx
        self._f0_path = swift_onnx
        self.default_model_sr = model_sr
        self.target_sr = target_sr
        self.hop_ms = hop_ms
        self.hop_48k = int(target_sr * hop_ms / 1000)
        self.hop_16k = int(16000 * hop_ms / 1000)
        self.win_16k = 2640  # 165ms -> 8 ContentVec frames -> 16 RVC frames (160ms)
        self.sola_len = min(self.hop_48k // 3, int(0.020 * target_sr))

        init_map: Dict[str, Tuple[str, int]] = {}
        if slot_models:
            for sid, (p, sr) in slot_models.items():
                if os.path.exists(p):
                    init_map[sid] = (p, int(sr))
        elif rknn_path and os.path.exists(rknn_path):
            init_map["default"] = (rknn_path, int(model_sr))
        self._initial_models = init_map
        self._loaded_slots: set[str] = set()
        self._reload_q: "queue.Queue[Tuple[str, str, int]]" = queue.Queue()

        self.cv_sess: Optional[ort.InferenceSession] = None
        self.f0_sess: Optional[ort.InferenceSession] = None
        self.cv_in: str = ""

        self._in_ring_16k = np.zeros(self.win_16k, dtype=np.float32)
        self._in_accum_16k: deque[float] = deque(maxlen=self.hop_16k * 6)
        self._out_fifo: deque[float] = deque(maxlen=self.hop_48k * 8)
        self._sola_tail = np.zeros(self.sola_len, dtype=np.float32)
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._stop = threading.Event()
        self._ready_ev = threading.Event()
        self._init_err: Optional[Exception] = None

        self.active_slot_id: str = next(iter(init_map.keys()), "default")
        self.pitch_shift_st: float = 0.0
        self.last_infer_ms: float = 0.0
        self._sin_phase = 0.0
        self.underruns = 0
        self._primed = False

        self._thread = threading.Thread(target=self._worker_loop, name="rvc-npu-worker", daemon=True)
        self._thread.start()
        self._ready_ev.wait(timeout=15.0)
        if self._init_err is not None:
            raise self._init_err

    def has_slot(self, slot_id: str) -> bool:
        return slot_id in self._loaded_slots or ("default" in self._loaded_slots)

    def register_slot_model(self, slot_id: str, rknn_path: str, model_sr: int = 32000) -> None:
        """Hot-load or replace a slot's RKNN model safely inside the NPU owner thread."""
        if os.path.exists(rknn_path):
            self._reload_q.put((slot_id, rknn_path, int(model_sr)))
            self._event.set()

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

    def _build_harmonic_source(self, f0_16: np.ndarray, model_sr: int) -> np.ndarray:
        upp = model_sr // 100
        total = len(f0_16) * upp
        f0_up = np.repeat(f0_16, upp)
        voiced = f0_up > 1.0
        phase_inc = np.where(voiced, 2.0 * math.pi * f0_up / model_sr, 0.0)
        phases = self._sin_phase + np.cumsum(phase_inc)
        self._sin_phase = float(phases[-1] % (2.0 * math.pi))
        sine = np.where(voiced, 0.1 * np.sin(phases), 0.0)
        noise = np.random.normal(0.0, 0.003, size=total)
        return (sine + noise).astype(np.float32)[None, None, :]

    def push_and_pull(
        self,
        block_48k: np.ndarray,
        pitch_shift_st: float,
        slot_id: Optional[str] = None,
    ) -> np.ndarray:
        if slot_id is not None and slot_id != self.active_slot_id:
            with self._lock:
                self.active_slot_id = slot_id
                self._out_fifo.clear()
                self._primed = False
                self._sola_tail.fill(0.0)
        self.pitch_shift_st = pitch_shift_st
        x16 = block_48k[::3]
        with self._lock:
            self._in_accum_16k.extend(x16.tolist())
            if len(self._in_accum_16k) >= self.hop_16k:
                self._event.set()
            n = len(block_48k)
            if not self._primed:
                # 1.5-hop cushion absorbs OS scheduling jitter -> zero steady-state underruns
                if len(self._out_fifo) >= int(self.hop_48k * 1.5):
                    self._primed = True
                else:
                    return np.zeros_like(block_48k, dtype=np.float32)
            if len(self._out_fifo) >= n:
                return np.array([self._out_fifo.popleft() for _ in range(n)], dtype=np.float32)
            self.underruns += 1
            self._primed = False
        return np.zeros_like(block_48k, dtype=np.float32)

    def _init_a76_onnx(self) -> None:
        """Initialize ONNXRuntime sessions inside the feature thread after pinning to A76 cores."""
        try:
            if hasattr(os, "sched_setaffinity"):
                os.sched_setaffinity(0, {4, 5, 6, 7})
        except Exception:
            pass
        so_cv = ort.SessionOptions()
        so_cv.intra_op_num_threads = 4
        so_cv.inter_op_num_threads = 1
        so_cv.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        so_f0 = ort.SessionOptions()
        so_f0.intra_op_num_threads = 1
        so_f0.inter_op_num_threads = 1
        so_f0.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.cv_sess = ort.InferenceSession(self._cv_path, sess_options=so_cv, providers=["CPUExecutionProvider"])
        self.f0_sess = ort.InferenceSession(self._f0_path, sess_options=so_f0, providers=["CPUExecutionProvider"])
        self.cv_in = self.cv_sess.get_inputs()[0].name

    def _extract_features_a76(self, wav_copy: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert self.cv_sess is not None and self.f0_sess is not None
        feats = self.cv_sess.run(None, {self.cv_in: wav_copy})[0]
        f0_raw, conf = self.f0_sess.run(
            None,
            {
                "audio": wav_copy,
                "fmin": np.array(50.0, dtype=np.float32),
                "fmax": np.array(900.0, dtype=np.float32),
            },
        )
        return feats, f0_raw, conf

    def _worker_loop(self) -> None:
        from rknnlite.api import RKNNLite

        try:
            if hasattr(os, "sched_setaffinity"):
                os.sched_setaffinity(0, {4, 5, 6, 7})
        except Exception:
            pass

        lites: Dict[str, Tuple[RKNNLite, int]] = {}
        feat_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rvc-a76-feat")

        def _load_one(sid: str, path: str, sr: int) -> None:
            lite = RKNNLite(verbose=False)
            if lite.load_rknn(path) != 0:
                raise RuntimeError(f"Failed to load RKNN model: {path}")
            if lite.init_runtime(core_mask=RKNNLite.NPU_CORE_0_1_2) != 0:
                raise RuntimeError(f"Failed to init RKNNLite 3-core runtime for {path}")
            old = lites.get(sid)
            lites[sid] = (lite, sr)
            self._loaded_slots.add(sid)
            if old is not None:
                try:
                    old[0].release()
                except Exception:
                    pass

        try:
            feat_pool.submit(self._init_a76_onnx).result(timeout=10.0)
            for sid, (path, sr) in self._initial_models.items():
                _load_one(sid, path, sr)
        except Exception as exc:
            self._init_err = exc
            self._ready_ev.set()
            feat_pool.shutdown(wait=False)
            return
        self._ready_ev.set()

        rnd = np.random.normal(0.0, 1.0, size=(1, 192, 16)).astype(np.float32)
        prev_job: Optional[Tuple[str, list]] = None

        while not self._stop.is_set():
            self._event.wait(timeout=0.05)
            self._event.clear()

            while not self._reload_q.empty():
                sid, rpath, rsr = self._reload_q.get_nowait()
                try:
                    _load_one(sid, rpath, rsr)
                    print(f"[rvc-npu] Hot-loaded slot '{sid}' -> {rpath} ({rsr}Hz)")
                except Exception as exc:
                    print(f"[rvc-npu] Hot-load failed for '{sid}':", exc)

            while not self._stop.is_set():
                with self._lock:
                    if len(self._in_accum_16k) < self.hop_16k:
                        break
                    hop16 = np.array([self._in_accum_16k.popleft() for _ in range(self.hop_16k)], dtype=np.float32)
                    shift_st = self.pitch_shift_st
                    req_slot = self.active_slot_id

                slot_key = req_slot if req_slot in lites else ("default" if "default" in lites else "")
                if not slot_key:
                    with self._lock:
                        self._out_fifo.extend([0.0] * self.hop_48k)
                    continue

                t0 = time.perf_counter()
                self._in_ring_16k = np.roll(self._in_ring_16k, -len(hop16))
                self._in_ring_16k[-len(hop16) :] = hop16

                is_silent = float(np.sqrt(np.mean(self._in_ring_16k ** 2))) < 0.0007
                if is_silent:
                    if prev_job is not None and prev_job[0] in lites:
                        p_lite, p_sr = lites[prev_job[0]]
                        out_wav = p_lite.inference(inputs=prev_job[1])[0].reshape(-1)
                        prev_job = None
                        self._push_audio_hop(out_wav, p_sr)
                    with self._lock:
                        self._out_fifo.extend([0.0] * self.hop_48k)
                    continue

                wav_copy = self._in_ring_16k[None, :].copy()
                fut_feat: Future = feat_pool.submit(self._extract_features_a76, wav_copy)

                # Concurrently execute previous hop on 3-core NPU while A76 extracts features
                if prev_job is not None and prev_job[0] in lites:
                    p_lite, p_sr = lites[prev_job[0]]
                    out_wav = p_lite.inference(inputs=prev_job[1])[0].reshape(-1)
                    if prev_job[0] == slot_key:
                        self._push_audio_hop(out_wav, p_sr)

                feats, f0_raw, conf = fut_feat.result()
                feats8 = (
                    feats[:, -8:, :]
                    if feats.shape[1] >= 8
                    else np.pad(feats, ((0, 0), (8 - feats.shape[1], 0), (0, 0)))
                )
                phone = np.repeat(feats8, 2, axis=1).astype(np.float32)

                f0_1d = f0_raw[0].astype(np.float32)
                f0_1d[conf[0] < 0.28] = 0.0
                if abs(shift_st) > 0.05:
                    f0_1d = f0_1d * (2.0 ** (shift_st / 12.0))
                f0_16 = np.interp(
                    np.linspace(0, max(1, len(f0_1d) - 1), 16),
                    np.arange(len(f0_1d)),
                    f0_1d,
                ).astype(np.float32)

                _, cur_sr = lites[slot_key]
                pitch = self._hz_to_mel_coarse(f0_16)[None, :]
                source = self._build_harmonic_source(f0_16, model_sr=cur_sr)
                prev_job = (slot_key, [phone, pitch, source, rnd])
                self.last_infer_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        feat_pool.shutdown(wait=False)
        for lite, _ in lites.values():
            try:
                lite.release()
            except Exception:
                pass

    def _push_audio_hop(self, out_wav: np.ndarray, model_sr: int) -> None:
        hop_model = int(model_sr * self.hop_ms / 1000)
        hop_m = out_wav[-hop_model:].astype(np.float32)
        if model_sr != self.target_sr:
            if _resample_poly is not None and model_sr == 32000 and self.target_sr == 48000:
                hop_out = _resample_poly(hop_m, 3, 2).astype(np.float32)
                if len(hop_out) != self.hop_48k:
                    hop_out = np.resize(hop_out, self.hop_48k)
            else:
                x_old = np.arange(len(hop_m), dtype=np.float64)
                x_new = np.linspace(0, max(1, len(hop_m) - 1), self.hop_48k)
                hop_out = np.interp(x_new, x_old, hop_m).astype(np.float32)
        else:
            hop_out = hop_m
        hop_out = np.tanh(hop_out * 2.2) * 0.88
        fade = np.linspace(0.0, 1.0, self.sola_len, dtype=np.float32)
        hop_out[: self.sola_len] = self._sola_tail * (1.0 - fade) + hop_out[: self.sola_len] * fade
        self._sola_tail = hop_out[-self.sola_len :].copy()
        with self._lock:
            self._out_fifo.extend(hop_out.tolist())

    def close(self) -> None:
        self._stop.set()
        self._event.set()
        self._thread.join(timeout=1.5)
