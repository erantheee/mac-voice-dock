"""Asynchronous multi-slot ONNX/CoreML RVC worker for macOS (Apple Silicon M-series).

API-identical `darwin` counterpart to `edge/rvc_npu_worker.py` (`NpuRvcWorker`):
- Feature thread runs `contentvec_int8.onnx` (4 CPU threads, ~8.5ms) + `swift.onnx` F0 (~2ms).
- Synthesizer runs on `CoreMLExecutionProvider` (falling back cleanly to `CPUExecutionProvider`),
  concurrently pipelined with the feature thread just like Khadas RK3588 A76 + NPU.
- Supports BOTH 4-input NPU-exported ONNX (`goblin_32k_16.onnx`, `lich_king_32k_16.onnx`,
  `husband_npu16.onnx`) AND 6-input dynamic RVC v2 ONNX (`husband_voice.onnx`).
- Provides `convert_utterance_48k()` so high-emotion acted TTS / paralinguistic clips can
  pass through the active character's neural RVC vocal tract for 100% timbre consistency.
"""

from __future__ import annotations

import atexit
import math
import os
import queue
import threading
import time
import weakref
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort

try:
    from scipy.signal import resample_poly as _resample_poly
except Exception:  # pragma: no cover
    _resample_poly = None


@dataclass
class _LoadedOnnxSlot:
    sess: ort.InferenceSession
    model_sr: int
    in_names: List[str]
    is_npu4: bool  # True = 4-input static-16 [phone, pitch, source/har_source, rnd]; False = 6-input dynamic RVC v2
    frames_t: int
    utt_sess: Optional[ort.InferenceSession] = None  # Optional dynamic-length RVC v2 session for fast full-phrase conversion


class MacOnnxRvcWorker:
    """Multi-slot real-time + utterance RVC worker on macOS CoreML + CPU ONNXRuntime."""

    def __init__(
        self,
        contentvec_onnx: str,
        swift_onnx: str,
        slot_models: Optional[Dict[str, Tuple[str, int]]] = None,
        hop_ms: int = 120,
        model_sr: int = 32000,
        target_sr: int = 48000,
    ) -> None:
        self._cv_path = contentvec_onnx
        self._f0_path = swift_onnx
        self.default_model_sr = model_sr
        self.target_sr = target_sr
        # Clamp hop_ms <= 100ms for static 160ms windows so we always keep 20ms right-edge padding
        # + 20ms true time-aligned SOLA overlap + 20ms left context!
        self.hop_ms = min(int(hop_ms), 100)
        self.hop_48k = int(target_sr * self.hop_ms / 1000)
        self.hop_16k = int(16000 * self.hop_ms / 1000)
        self.win_16k = 2640  # 165ms -> 8 ContentVec frames -> 16 RVC frames (160ms)
        self.sola_ms = 20
        self.right_pad_ms = 20
        self.sola_len = int(target_sr * self.sola_ms / 1000)
        self.search_len = int(target_sr * 0.006)  # +-6ms pitch-period phase search

        init_map: Dict[str, Tuple[str, int]] = {}
        if slot_models:
            for sid, (p, sr) in slot_models.items():
                if os.path.exists(p):
                    init_map[sid] = (p, int(sr))
        self._initial_models = init_map
        self._loaded_slots: set[str] = set()
        self._slots_ref: Dict[str, _LoadedOnnxSlot] = {}
        self._reload_q: "queue.Queue[Tuple[str, str, int]]" = queue.Queue()

        self.cv_sess: Optional[ort.InferenceSession] = None
        self.f0_sess: Optional[ort.InferenceSession] = None
        self.cv_in: str = ""
        self._utt_lock = threading.Lock()
        self._synth_lock = threading.Lock()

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

        self._thread = threading.Thread(target=self._worker_loop, name="rvc-mac-worker", daemon=True)
        self._thread.start()
        self._ready_ev.wait(timeout=30.0)
        if self._init_err is not None:
            raise self._init_err

        self_ref = weakref.ref(self)
        atexit.register(lambda: (self_ref() is not None and self_ref().close()))

    @staticmethod
    def _downsample_48k_to_16k(pcm_48k: np.ndarray) -> np.ndarray:
        if len(pcm_48k) == 0:
            return np.zeros(0, dtype=np.float32)
        if _resample_poly is not None and len(pcm_48k) >= 24:
            return _resample_poly(pcm_48k, 1, 3).astype(np.float32)
        if len(pcm_48k) >= 3:
            filt = np.convolve(pcm_48k, np.array([0.25, 0.5, 0.25], dtype=np.float32), mode="same")
            return filt[::3].astype(np.float32)
        return pcm_48k[::3].astype(np.float32)

    @staticmethod
    def _sola_stitch(prev_tail: np.ndarray, cur_ext: np.ndarray, hop_len: int, sola_len: int, search_len: int) -> Tuple[np.ndarray, np.ndarray]:
        """True time-aligned cross-correlation SOLA stitch returning `(stitched_hop, next_tail)`."""
        need = hop_len + sola_len
        if len(cur_ext) < need:
            cur_ext = np.pad(cur_ext, (0, need - len(cur_ext)))
        max_off = min(search_len, max(0, len(cur_ext) - need))
        best_off = 0
        if max_off > 0 and float(np.max(np.abs(prev_tail))) > 1e-4:
            best_corr = -1e18
            step = 4  # 12kHz grid search for <0.05ms CPU cost
            p_sub = prev_tail[::step]
            p_norm = float(np.sqrt(np.dot(p_sub, p_sub)) + 1e-8)
            for off in range(0, max_off + 1, step):
                c_sub = cur_ext[off : off + sola_len : step]
                c_norm = float(np.sqrt(np.dot(c_sub, c_sub)) + 1e-8)
                corr = float(np.dot(p_sub, c_sub)) / (p_norm * c_norm)
                if corr > best_corr:
                    best_corr = corr
                    best_off = off

        seg = cur_ext[best_off : best_off + need].copy()
        w = 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, sola_len, dtype=np.float32))
        blended_head = prev_tail * (1.0 - w) + seg[:sola_len] * w
        # Output length is `hop_len`: `[blended_head (sola_len), middle (hop_len - sola_len)]`,
        # while the last `sola_len` (`seg[hop_len : hop_len + sola_len]`) becomes `next_tail` (NOT played yet!)
        out_hop = np.concatenate([blended_head, seg[sola_len:hop_len]]).astype(np.float32)
        next_tail = seg[hop_len : hop_len + sola_len].copy()
        return out_hop, next_tail

    def has_slot(self, slot_id: str) -> bool:
        return slot_id in self._loaded_slots or ("default" in self._loaded_slots)

    def register_slot_model(self, slot_id: str, onnx_path: str, model_sr: int = 32000) -> None:
        if os.path.exists(onnx_path):
            self._reload_q.put((slot_id, onnx_path, int(model_sr)))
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

    def _build_harmonic_source(self, f0_frames: np.ndarray, model_sr: int) -> np.ndarray:
        upp = model_sr // 100
        total = len(f0_frames) * upp
        f0_up = np.repeat(f0_frames, upp)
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
        x16 = self._downsample_48k_to_16k(block_48k)
        with self._lock:
            self._in_accum_16k.extend(x16.tolist())
            if len(self._in_accum_16k) >= self.hop_16k:
                self._event.set()
            n = len(block_48k)
            if not self._primed:
                if len(self._out_fifo) >= int(self.hop_48k * 1.5):
                    self._primed = True
                else:
                    return np.zeros_like(block_48k, dtype=np.float32)
            if len(self._out_fifo) >= n:
                return np.array([self._out_fifo.popleft() for _ in range(n)], dtype=np.float32)
            self.underruns += 1
            self._primed = False
        return np.zeros_like(block_48k, dtype=np.float32)

    def _init_feature_onnx(self) -> None:
        so_cv = ort.SessionOptions()
        so_cv.intra_op_num_threads = 4
        so_cv.inter_op_num_threads = 1
        so_cv.log_severity_level = 3
        so_cv.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        so_f0 = ort.SessionOptions()
        so_f0.intra_op_num_threads = 1
        so_f0.inter_op_num_threads = 1
        so_f0.log_severity_level = 3
        so_f0.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.cv_sess = ort.InferenceSession(self._cv_path, sess_options=so_cv, providers=["CPUExecutionProvider"])
        self.f0_sess = ort.InferenceSession(self._f0_path, sess_options=so_f0, providers=["CPUExecutionProvider"])
        self.cv_in = self.cv_sess.get_inputs()[0].name

    def _extract_features(self, wav_copy: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert self.cv_sess is not None and self.f0_sess is not None
        with self._utt_lock:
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

    @staticmethod
    def _create_rvc_session(path: str, model_sr: int, dynamic_utt_path: str = "") -> _LoadedOnnxSlot:
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        so.inter_op_num_threads = 1
        so.log_severity_level = 3
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        # First inspect model signature quickly on CPU so dynamic-shape RVC v2 models
        # never trigger CoreML dynamic-shape MLProgram recompilation stalls.
        cpu_probe = ort.InferenceSession(path, sess_options=so, providers=["CPUExecutionProvider"])
        ins = cpu_probe.get_inputs()
        in_names = [i.name for i in ins]
        is_npu4 = len(in_names) == 4 and "phone_lengths" not in in_names
        ph_shape = ins[0].shape
        frames_t = int(ph_shape[1]) if (len(ph_shape) >= 2 and isinstance(ph_shape[1], int)) else 16

        avail = ort.get_available_providers()
        if is_npu4 and "CoreMLExecutionProvider" in avail:
            cache_dir = os.path.join(os.path.dirname(os.path.abspath(path)), ".coreml_cache")
            os.makedirs(cache_dir, exist_ok=True)
            providers: List[object] = [
                ("CoreMLExecutionProvider", {"ModelCacheDirectory": cache_dir}),
                "CPUExecutionProvider",
            ]
            # Release probe before opening CoreML session
            del cpu_probe
            sess = ort.InferenceSession(path, sess_options=so, providers=providers)
        else:
            sess = cpu_probe

        # Infer actual sample rate from static output shape if available (5120 @ 16f = 32k, 7680 @ 16f = 48k)
        out_shape = sess.get_outputs()[0].shape
        if is_npu4 and len(out_shape) >= 3 and isinstance(out_shape[-1], int):
            inferred_sr = int(round(out_shape[-1] / (frames_t * 0.01)))
            if inferred_sr in (32000, 40000, 48000):
                model_sr = inferred_sr

        utt_sess: Optional[ort.InferenceSession] = None
        if dynamic_utt_path and os.path.exists(dynamic_utt_path):
            utt_sess = ort.InferenceSession(dynamic_utt_path, sess_options=so, providers=["CPUExecutionProvider"])
        return _LoadedOnnxSlot(sess=sess, model_sr=model_sr, in_names=in_names, is_npu4=is_npu4, frames_t=frames_t, utt_sess=utt_sess)

    def _run_slot_synth(self, slot: _LoadedOnnxSlot, phone: np.ndarray, f0_frames: np.ndarray, rnd: np.ndarray) -> np.ndarray:
        pitch = self._hz_to_mel_coarse(f0_frames)[None, :]
        if slot.is_npu4:
            if "nsff0" in slot.in_names:
                third = f0_frames[None, :].astype(np.float32)
            else:
                third = self._build_harmonic_source(f0_frames, model_sr=slot.model_sr)
            r_slice = rnd if rnd.shape[-1] == slot.frames_t else np.random.normal(0.0, 1.0, size=(1, 192, slot.frames_t)).astype(np.float32)
            feed = {
                slot.in_names[0]: phone,
                slot.in_names[1]: pitch,
                slot.in_names[2]: third,
                slot.in_names[3]: r_slice,
            }
        else:
            t_len = phone.shape[1]
            feed = {
                "phone": phone,
                "phone_lengths": np.array([t_len], dtype=np.int64),
                "sid": np.array([0], dtype=np.int64),
                "rate": np.array([1.0], dtype=np.float32),
                "pitch": pitch,
                "nsff0": f0_frames[None, :].astype(np.float32),
            }
        with self._synth_lock:
            return slot.sess.run(None, feed)[0].reshape(-1)

    def convert_utterance_48k(
        self,
        pcm_48k: np.ndarray,
        slot_id: str,
        pitch_shift_st: float = 0.0,
    ) -> np.ndarray:
        """Convert a full 48kHz utterance (e.g. acted TTS / emotional clip) through a neural RVC slot."""
        slot = self._slots_ref.get(slot_id)
        if slot is None or len(pcm_48k) < 960 or self.cv_sess is None or self.f0_sess is None:
            return pcm_48k

        wav16 = self._downsample_48k_to_16k(pcm_48k)
        if len(wav16) < 400:
            return pcm_48k

        if not slot.is_npu4 or slot.utt_sess is not None:
            # Dynamic-length RVC v2 ONNX converts the whole phrase in a single fast pass (<95ms for 2s audio)
            feats, f0_raw, conf = self._extract_features(wav16[None, :])
            phone = np.repeat(feats, 2, axis=1).astype(np.float32)
            t_frames = phone.shape[1]
            f0_1d = f0_raw[0].astype(np.float32)
            f0_1d[conf[0] < 0.28] = 0.0
            if abs(pitch_shift_st) > 0.05:
                f0_1d = f0_1d * (2.0 ** (pitch_shift_st / 12.0))
            f0_interp = np.interp(
                np.linspace(0, max(1, len(f0_1d) - 1), t_frames),
                np.arange(len(f0_1d)),
                f0_1d,
            ).astype(np.float32)
            if slot.utt_sess is not None:
                pitch = self._hz_to_mel_coarse(f0_interp)[None, :]
                feed = {
                    "phone": phone,
                    "phone_lengths": np.array([t_frames], dtype=np.int64),
                    "sid": np.array([0], dtype=np.int64),
                    "rate": np.array([1.0], dtype=np.float32),
                    "pitch": pitch,
                    "nsff0": f0_interp[None, :].astype(np.float32),
                }
                with self._synth_lock:
                    out_m = slot.utt_sess.run(None, feed)[0].reshape(-1)
            else:
                rnd = np.random.normal(0.0, 1.0, size=(1, 192, max(16, t_frames))).astype(np.float32)
                out_m = self._run_slot_synth(slot, phone, f0_interp, rnd)
            out_48 = self._resample_to_48k(out_m, slot.model_sr, target_len=len(pcm_48k))
            return (np.tanh(out_48 * 1.15) * 0.88).astype(np.float32)

        # Static-window NPU4 ONNX: 100ms hop inside 160ms window, discarding 20ms right conv edge + 20ms true SOLA
        win_16 = int(16000 * (slot.frames_t * 0.01 + 0.005))
        hop_16 = int(16000 * 0.10)
        hop_48 = int(48000 * 0.10)
        sola = int(48000 * 0.020)
        search = int(48000 * 0.006)
        right_pad_m = int(slot.model_sr * 0.020)
        ext_m = int(slot.model_sr * (0.10 + 0.020 + 0.006))
        ext_48 = hop_48 + sola + search

        ring = np.zeros(win_16, dtype=np.float32)
        tail = np.zeros(sola, dtype=np.float32)
        rnd = np.random.normal(0.0, 1.0, size=(1, 192, slot.frames_t)).astype(np.float32)
        chunks_out: List[np.ndarray] = []

        padded = np.pad(wav16, (int(16000 * 0.04), hop_16 * 2))
        for off in range(0, len(padded) - hop_16 + 1, hop_16):
            h = padded[off : off + hop_16]
            ring = np.roll(ring, -len(h))
            ring[-len(h) :] = h
            feats, f0_raw, conf = self._extract_features(ring[None, :])
            half_t = slot.frames_t // 2
            feats_k = feats[:, -half_t:, :] if feats.shape[1] >= half_t else np.pad(feats, ((0, 0), (half_t - feats.shape[1], 0), (0, 0)))
            phone = np.repeat(feats_k, 2, axis=1).astype(np.float32)
            f0_1d = f0_raw[0].astype(np.float32)
            f0_1d[conf[0] < 0.28] = 0.0
            if abs(pitch_shift_st) > 0.05:
                f0_1d = f0_1d * (2.0 ** (pitch_shift_st / 12.0))
            f0_k = np.interp(
                np.linspace(0, max(1, len(f0_1d) - 1), slot.frames_t),
                np.arange(len(f0_1d)),
                f0_1d,
            ).astype(np.float32)
            out_m = self._run_slot_synth(slot, phone, f0_k, rnd)
            end_m = len(out_m) - right_pad_m
            start_m = max(0, end_m - ext_m)
            slice_48 = self._resample_to_48k(out_m[start_m:end_m], slot.model_sr, target_len=ext_48)
            slice_48 = (np.tanh(slice_48 * 1.15) * 0.88).astype(np.float32)
            hop_stitched, tail = self._sola_stitch(tail, slice_48, hop_48, sola, search)
            chunks_out.append(hop_stitched)

        if not chunks_out:
            return pcm_48k
        # Drop the initial 40ms lookahead latency shift so output aligns cleanly with input length
        joined = np.concatenate(chunks_out)
        trim_lead = min(int(48000 * 0.04), max(0, len(joined) - len(pcm_48k)))
        joined = joined[trim_lead : trim_lead + len(pcm_48k)]
        if len(joined) < len(pcm_48k):
            joined = np.pad(joined, (0, len(pcm_48k) - len(joined)))
        return joined.astype(np.float32)

    def _resample_to_48k(self, wav_m: np.ndarray, model_sr: int, target_len: int) -> np.ndarray:
        if model_sr == self.target_sr:
            out = wav_m.astype(np.float32)
        elif _resample_poly is not None and model_sr == 32000 and self.target_sr == 48000:
            out = _resample_poly(wav_m, 3, 2).astype(np.float32)
        elif _resample_poly is not None and model_sr == 40000 and self.target_sr == 48000:
            out = _resample_poly(wav_m, 6, 5).astype(np.float32)
        else:
            x_old = np.arange(len(wav_m), dtype=np.float64)
            x_new = np.linspace(0, max(1, len(wav_m) - 1), target_len)
            out = np.interp(x_new, x_old, wav_m).astype(np.float32)
        if len(out) != target_len:
            out = np.resize(out, target_len)
        return out

    def _worker_loop(self) -> None:
        feat_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rvc-mac-feat")

        def _load_one(sid: str, path: str, sr: int) -> None:
            dyn_utt = "models/husband_voice.onnx" if ("husband" in sid or "husband" in path) and os.path.exists("models/husband_voice.onnx") else ""
            loaded = self._create_rvc_session(path, sr, dynamic_utt_path=dyn_utt)
            self._slots_ref[sid] = loaded
            self._loaded_slots.add(sid)

        try:
            feat_pool.submit(self._init_feature_onnx).result(timeout=15.0)
            for sid, (path, sr) in self._initial_models.items():
                _load_one(sid, path, sr)
        except Exception as exc:
            self._init_err = exc
            self._ready_ev.set()
            feat_pool.shutdown(wait=False)
            return
        self._ready_ev.set()

        rnd = np.random.normal(0.0, 1.0, size=(1, 192, 16)).astype(np.float32)
        prev_job: Optional[Tuple[str, np.ndarray, np.ndarray]] = None

        while not self._stop.is_set():
            self._event.wait(timeout=0.05)
            self._event.clear()

            while not self._reload_q.empty():
                sid, rpath, rsr = self._reload_q.get_nowait()
                try:
                    _load_one(sid, rpath, rsr)
                    print(f"[rvc-mac] Hot-loaded slot '{sid}' -> {rpath} ({self._slots_ref[sid].model_sr}Hz)")
                except Exception as exc:
                    print(f"[rvc-mac] Hot-load failed for '{sid}':", exc)

            while not self._stop.is_set():
                with self._lock:
                    if len(self._in_accum_16k) < self.hop_16k:
                        break
                    hop16 = np.array([self._in_accum_16k.popleft() for _ in range(self.hop_16k)], dtype=np.float32)
                    shift_st = self.pitch_shift_st
                    req_slot = self.active_slot_id

                slot_key = req_slot if req_slot in self._slots_ref else ("default" if "default" in self._slots_ref else "")
                if not slot_key:
                    with self._lock:
                        self._out_fifo.extend([0.0] * self.hop_48k)
                    continue

                t0 = time.perf_counter()
                self._in_ring_16k = np.roll(self._in_ring_16k, -len(hop16))
                self._in_ring_16k[-len(hop16) :] = hop16

                is_silent = float(np.sqrt(np.mean(self._in_ring_16k ** 2))) < 0.0007
                if is_silent:
                    if prev_job is not None and prev_job[0] in self._slots_ref:
                        p_slot = self._slots_ref[prev_job[0]]
                        out_wav = self._run_slot_synth(p_slot, prev_job[1], prev_job[2], rnd)
                        prev_job = None
                        self._push_audio_hop(out_wav, p_slot.model_sr)
                    with self._lock:
                        self._out_fifo.extend([0.0] * self.hop_48k)
                    continue

                wav_copy = self._in_ring_16k[None, :].copy()
                fut_feat: Future = feat_pool.submit(self._extract_features, wav_copy)

                # Concurrently synthesize previous hop on CoreML while CPU extracts ContentVec+Swift
                if prev_job is not None and prev_job[0] in self._slots_ref:
                    p_slot = self._slots_ref[prev_job[0]]
                    out_wav = self._run_slot_synth(p_slot, prev_job[1], prev_job[2], rnd)
                    if prev_job[0] == slot_key:
                        self._push_audio_hop(out_wav, p_slot.model_sr)

                feats, f0_raw, conf = fut_feat.result()
                cur_slot = self._slots_ref[slot_key]
                half_t = max(4, cur_slot.frames_t // 2)
                feats_k = (
                    feats[:, -half_t:, :]
                    if feats.shape[1] >= half_t
                    else np.pad(feats, ((0, 0), (half_t - feats.shape[1], 0), (0, 0)))
                )
                phone = np.repeat(feats_k, 2, axis=1).astype(np.float32)

                f0_1d = f0_raw[0].astype(np.float32)
                f0_1d[conf[0] < 0.28] = 0.0
                if abs(shift_st) > 0.05:
                    f0_1d = f0_1d * (2.0 ** (shift_st / 12.0))
                f0_k = np.interp(
                    np.linspace(0, max(1, len(f0_1d) - 1), phone.shape[1]),
                    np.arange(len(f0_1d)),
                    f0_1d,
                ).astype(np.float32)

                prev_job = (slot_key, phone, f0_k)
                self.last_infer_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        feat_pool.shutdown(wait=True)

    def _push_audio_hop(self, out_wav: np.ndarray, model_sr: int) -> None:
        right_pad_m = int(model_sr * self.right_pad_ms / 1000)
        ext_ms = self.hop_ms + self.sola_ms + 6
        ext_m = int(model_sr * ext_ms / 1000)
        ext_48 = self.hop_48k + self.sola_len + self.search_len

        end_m = max(ext_m, len(out_wav) - right_pad_m)
        start_m = max(0, end_m - ext_m)
        hop_m = out_wav[start_m:end_m].astype(np.float32)
        slice_48 = self._resample_to_48k(hop_m, model_sr, target_len=ext_48)
        slice_48 = (np.tanh(slice_48 * 1.15) * 0.88).astype(np.float32)
        hop_out, self._sola_tail = self._sola_stitch(
            self._sola_tail,
            slice_48,
            self.hop_48k,
            self.sola_len,
            self.search_len,
        )
        with self._lock:
            self._out_fifo.extend(hop_out.tolist())

    def close(self) -> None:
        if self._stop.is_set():
            return
        self._stop.set()
        self._event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=3.0)
        with self._synth_lock:
            self._slots_ref.clear()
            self._loaded_slots.clear()
        with self._utt_lock:
            self.cv_sess = None
            self.f0_sess = None
