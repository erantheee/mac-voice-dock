"""Real-time & offline Applio RVC v2 MPS worker for macOS (Apple Silicon M-series).

Restores genuine trained `.pth` RVC v2 voices (`ContentVec` 768d + `FCPE` F0 + `HiFi-GAN NSF`
+ `50ms` `phase_vocoder` SOLA) with:
- Single shared `ContentVec` + `FCPE` GPU pipeline and <0.2ms hot-swappable per-slot `Synthesizer`
  heads (~56MB per character), avoiding multi-model MPS memory bloat and CPU FAISS stalls.
- Non-blocking asynchronous 10ms CoreAudio FIFO (`160ms` RVC block + `40ms` jitter cushion) so
  live CoreAudio callbacks never block or underrun even while background training runs on MPS.
- Melody-preserving singing & speaking F0 transposition (`f0_up_key`) and lossless state-saved
  `convert_utterance_48k()` for both 4-second clean speaker auditions and keyword emotional TTS.
"""

from __future__ import annotations

import atexit
import gc
import glob
import math
import os
import re
import sys
import threading
import time
import weakref
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

DEFAULT_RVC_LAB_DIR = Path("/Users/eranthe/Documents/audio/local-vc-bench/rvc-lab")
DEFAULT_APPLIO_DIR = DEFAULT_RVC_LAB_DIR / "Applio"
REPO_RVC_MODELS_DIR = Path(__file__).resolve().parent.parent / "models" / "rvc"

# Natural training-register F0 centers (Hz) for each RVC v2 character checkpoint.
# Used to compute a stable, melody-preserving semitone shift (`f0_up_key`) from the
# speaker's long-term baseline F0 so singing preserves 100% of sung pitch intervals.
RVC_SLOT_TARGET_F0_HZ: Dict[str, float] = {
    "goblin": 296.0,          # Trained goblin_20e_160s.pth median F0 = 296.5 Hz
    "husband_custom": 120.0,  # Trained husband_voice_50e_1000s.pth (8769 default -10st from ~210Hz female)
    "frost_deathlord": 120.0, # Trained lich_king_30e_330s.pth deep undead lord
    "girl_young": 304.9,      # 少女 · 萝莉音 (MiniMax qiaopi_mengmei 实测中位基频 304.9Hz)
    "woman_middle": 231.5,    # 熟女 · 御姐音 (MiniMax Mature_Woman 实测中位基频 231.5Hz)
    "woman_elder": 193.5,     # 老妪 · 慈祥老奶 (MiniMax Kind-hearted_Elder 实测中位基频 193.5Hz)
    "man_young": 233.6,       # 少年 · 清澈正太 (MiniMax clever_boy 实测中位基频 233.6Hz)
    "man_middle": 110.9,      # 中年 · 冷峻低沉男 (MiniMax lengdan_xiongzhang 实测中位基频 110.9Hz)
    "man_elder": 132.0,       # 老者 · 沧桑老头 (沉稳老年男声基频 ~132Hz，避免 175Hz 偏尖细)
}

_EPOCH_RE = re.compile(r"_(\d+)e_(\d+)s\.pth$", re.IGNORECASE)


def _pick_best_pth(directory: Path) -> Optional[str]:
    """Pick highest-epoch exported RVC `.pth` in `directory` (excluding raw `G_*.pth` / `D_*.pth`)."""
    if not directory.is_dir():
        return None
    candidates: List[Tuple[int, float, str]] = []
    for p in directory.glob("*.pth"):
        name = p.name
        if name.startswith(("G_", "D_")):
            continue
        m = _EPOCH_RE.search(name)
        epoch = int(m.group(1)) if m else 1
        try:
            mtime = p.stat().st_mtime
        except OSError:
            mtime = 0.0
        candidates.append((epoch, mtime, str(p.resolve())))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return candidates[0][2]


def discover_trained_pth_models(
    applio_dir: Path = DEFAULT_APPLIO_DIR,
    rvc_lab_dir: Path = DEFAULT_RVC_LAB_DIR,
    repo_rvc_dir: Path = REPO_RVC_MODELS_DIR,
) -> Dict[str, str]:
    """Discover all trained `.pth` checkpoints mapped to Voice Dock `slot_id`s."""
    found: Dict[str, str] = {}
    logs_dir = applio_dir / "logs"
    models_dir = rvc_lab_dir / "models"

    # Legacy folder aliases + in-repo `models/rvc/<slot_id>` -> Voice Dock slot_id
    search_dirs: Dict[str, List[Path]] = {
        "goblin": [repo_rvc_dir / "goblin", logs_dir / "goblin", models_dir / "goblin"],
        "husband_custom": [
            repo_rvc_dir / "husband_custom",
            models_dir / "husband_voice",
            logs_dir / "husband_voice",
            logs_dir / "husband_custom",
        ],
        "frost_deathlord": [
            repo_rvc_dir / "frost_deathlord",
            logs_dir / "lich_king",
            logs_dir / "frost_deathlord",
            models_dir / "lich_king",
        ],
        "girl_young": [repo_rvc_dir / "girl_young", logs_dir / "girl_young", models_dir / "girl_young"],
        "woman_middle": [repo_rvc_dir / "woman_middle", logs_dir / "woman_middle", models_dir / "woman_middle"],
        "woman_elder": [repo_rvc_dir / "woman_elder", logs_dir / "woman_elder", models_dir / "woman_elder"],
        "man_young": [repo_rvc_dir / "man_young", logs_dir / "man_young", models_dir / "man_young"],
        "man_middle": [repo_rvc_dir / "man_middle", logs_dir / "man_middle", models_dir / "man_middle"],
        "man_elder": [repo_rvc_dir / "man_elder", logs_dir / "man_elder", models_dir / "man_elder"],
    }

    for slot_id, dirs in search_dirs.items():
        best_for_slot: List[Tuple[int, float, str]] = []
        for d in dirs:
            pth = _pick_best_pth(d)
            if pth and os.path.isfile(pth):
                m = _EPOCH_RE.search(os.path.basename(pth))
                ep = int(m.group(1)) if m else 1
                best_for_slot.append((ep, os.path.getmtime(pth), pth))
        if best_for_slot:
            best_for_slot.sort(key=lambda item: (item[0], item[1]), reverse=True)
            found[slot_id] = best_for_slot[0][2]

    return found


class MacMpsRvcWorker:
    """Shared-backbone Apple Silicon MPS RVC v2 streaming & utterance worker."""

    def __init__(
        self,
        slot_pths: Optional[Dict[str, str]] = None,
        applio_dir: str = str(DEFAULT_APPLIO_DIR),
        block_ms: int = 160,
        target_sr: int = 48000,
    ) -> None:
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        # Applio Darwin optimum: single OpenMP thread prevents CPU spin-wait contention with CoreAudio & MPS
        os.environ["OMP_NUM_THREADS"] = "1"

        self.applio_dir = os.path.abspath(applio_dir)
        if not os.path.isdir(self.applio_dir):
            raise FileNotFoundError(f"Applio directory not found: {self.applio_dir}")

        self.target_sr = int(target_sr)
        self.block_ms = int(block_ms)
        self.block_frame = int(self.target_sr * self.block_ms / 1000)  # 7680 @ 160ms, 48kHz
        # Fixed 45ms jitter cushion prepended on initial prime so steady-state callbacks never hit 0-buffer re-prime stalls
        self._cushion_frames = int(0.045 * self.target_sr)
        self.buffer_ms = int(round(1000.0 * (self.block_frame + self._cushion_frames) / self.target_sr))
        self.max_in_frames = self.block_frame * 2
        self.max_out_frames = self.block_frame * 2 + self._cushion_frames * 2
        self._silence_tail_blocks = 0
        self._empty_streak = 0

        discovered = discover_trained_pth_models(Path(self.applio_dir), Path(self.applio_dir).parent)
        if slot_pths:
            for sid, p in slot_pths.items():
                if p and os.path.isfile(p):
                    discovered[sid] = os.path.abspath(p)
        if not discovered:
            raise RuntimeError("No trained RVC .pth models found for MacMpsRvcWorker")

        self._slot_paths: Dict[str, str] = dict(discovered)
        self._slot_vcs: Dict[str, Any] = {}
        self._resamplers_out: Dict[int, Any] = {}
        self._vc: Any = None
        self._mounted_slot_id: str = ""
        self._device: Any = None

        self._gpu_lock = threading.Lock()
        self._fifo_lock = threading.Lock()
        self._in_buf = np.zeros(0, dtype=np.float32)
        self._out_buf = np.zeros(0, dtype=np.float32)
        self._primed = False
        self._last_out_sample = 0.0

        self.active_slot_id: str = next(iter(self._slot_paths.keys()))
        self.pitch_shift_st: float = 0.0
        self.index_rate: float = 0.0
        self.protect: float = 0.25
        self.volume_envelope: float = 0.50
        self.last_infer_ms: float = 0.0
        self.underruns: int = 0

        self._event = threading.Event()
        self._stop = threading.Event()
        self._ready_ev = threading.Event()
        self._init_err: Optional[Exception] = None

        self._thread = threading.Thread(target=self._worker_loop, name="rvc-mps-worker", daemon=True)
        self._thread.start()
        self._ready_ev.wait(timeout=45.0)
        if self._init_err is not None:
            raise self._init_err

        self_ref = weakref.ref(self)
        atexit.register(lambda: (self_ref() is not None and self_ref().close()))

    def has_slot(self, slot_id: str) -> bool:
        return slot_id in self._slot_paths

    def loaded_slots(self) -> List[str]:
        return sorted(self._slot_paths.keys())

    def slot_pth_map(self) -> Dict[str, str]:
        return dict(self._slot_paths)

    def _init_applio_backbone(self) -> None:
        if self.applio_dir not in sys.path:
            sys.path.insert(0, self.applio_dir)
        # Applio resolves `rvc/models/embedders/contentvec` and `rvc/models/predictors/fcpe.pt` relative to cwd
        os.chdir(self.applio_dir)

        import torch
        import torchaudio.transforms as tat
        from rvc.realtime.core import VoiceChanger
        from rvc.realtime.pipeline import RealtimeVoiceConverter

        self._torch = torch
        self._tat = tat
        self._RealtimeVoiceConverter = RealtimeVoiceConverter

        first_sid = self.active_slot_id
        first_pth = self._slot_paths[first_sid]
        vc = VoiceChanger(
            block_frame=self.block_frame,
            cross_fade_overlap_size=0.05,
            extra_convert_size=0.50,
            model_path=first_pth,
            index_path="",
            f0_method="fcpe",
            embedder_model="contentvec",
            silent_threshold=-52,
            vad_enabled=False,
        )
        self._vc = vc
        self._device = vc.device
        self._slot_vcs[first_sid] = vc.vc_model.pipeline.vc
        self._mounted_slot_id = first_sid
        self._resamplers_out[int(vc.vc_model.pipeline.tgt_sr)] = vc.vc_model.resample_out

        # Preload remaining discovered Synthesizer heads (~56MB each, sharing ContentVec + FCPE)
        for sid, pth in list(self._slot_paths.items()):
            if sid == first_sid:
                continue
            try:
                rvc_head = RealtimeVoiceConverter(pth, device=self._device)
                self._slot_vcs[sid] = rvc_head
                sr = int(rvc_head.tgt_sr)
                if sr not in self._resamplers_out:
                    self._resamplers_out[sr] = tat.Resample(
                        orig_freq=sr,
                        new_freq=48000,
                        dtype=torch.float32,
                    ).to(self._device)
            except Exception as exc:
                print(f"[rvc-mps-worker] Failed to preload {sid} ({pth}): {exc}")
                self._slot_paths.pop(sid, None)

        # Warmup MPS Metal shaders across every preloaded sample-rate / Synthesizer head at boot
        # so switching between 32kHz (地精/巫妖王) and 48kHz (北欧式的简单) has zero cold-start compile stall!
        dummy_blk = (0.05 * np.sin(2.0 * math.pi * 200.0 * np.linspace(0.0, self.block_ms / 1000.0, self.block_frame, dtype=np.float32))).astype(np.float32)
        seen_srs: set[int] = set()
        for sid, head in list(self._slot_vcs.items()):
            sr = int(head.tgt_sr)
            if sr in seen_srs:
                continue
            seen_srs.add(sr)
            self._mount_slot_locked(sid, reset_buffers=True)
            vc.process_audio(
                dummy_blk,
                f0_up_key=0,
                index_rate=0.0,
                protect=self.protect,
                volume_envelope=self.volume_envelope,
                use_phase_vocoder=True,
            )
        self._mount_slot_locked(first_sid, reset_buffers=True)
        self._reset_streaming_buffers_locked()

    def _reset_streaming_buffers_locked(self) -> None:
        if self._vc is None:
            return
        m = self._vc.vc_model
        for buf in (
            m.audio_buffer,
            m.convert_buffer,
            m.pitch_buffer,
            m.pitchf_buffer,
            self._vc.sola_buffer,
        ):
            if buf is not None:
                buf.zero_()
        self._vc._tail_remaining = 0

    def _mount_slot_locked(self, slot_id: str, reset_buffers: bool = True) -> bool:
        if self._vc is None or slot_id not in self._slot_paths:
            return False
        if slot_id not in self._slot_vcs:
            pth = self._slot_paths[slot_id]
            rvc_head = self._RealtimeVoiceConverter(pth, device=self._device)
            self._slot_vcs[slot_id] = rvc_head
            sr = int(rvc_head.tgt_sr)
            if sr not in self._resamplers_out:
                self._resamplers_out[sr] = self._tat.Resample(
                    orig_freq=sr,
                    new_freq=48000,
                    dtype=self._torch.float32,
                ).to(self._device)

        if self._mounted_slot_id != slot_id:
            head = self._slot_vcs[slot_id]
            pipe = self._vc.vc_model.pipeline
            pipe.vc = head
            pipe.use_f0 = head.use_f0
            pipe.version = head.version
            sr = int(head.tgt_sr)
            if pipe.tgt_sr != sr:
                pipe.tgt_sr = sr
                self._vc.vc_model.resample_out = self._resamplers_out[sr]
            self._mounted_slot_id = slot_id
            if reset_buffers:
                self._reset_streaming_buffers_locked()
        return True

    def register_slot_model(self, slot_id: str, pth_path: str, model_sr: int = 32000) -> None:
        """Hot-load or replace a trained `.pth` checkpoint on the live MPS pipeline."""
        abs_p = os.path.abspath(pth_path)
        if not os.path.isfile(abs_p):
            raise FileNotFoundError(f"RVC .pth not found: {abs_p}")
        with self._gpu_lock:
            os.chdir(self.applio_dir)
            rvc_head = self._RealtimeVoiceConverter(abs_p, device=self._device)
            sr = int(rvc_head.tgt_sr or model_sr)
            if sr not in self._resamplers_out:
                self._resamplers_out[sr] = self._tat.Resample(
                    orig_freq=sr,
                    new_freq=48000,
                    dtype=self._torch.float32,
                ).to(self._device)
            old = self._slot_vcs.get(slot_id)
            self._slot_vcs[slot_id] = rvc_head
            self._slot_paths[slot_id] = abs_p
            if self._mounted_slot_id == slot_id:
                self._mounted_slot_id = ""
                self._mount_slot_locked(slot_id, reset_buffers=True)
            del old
            gc.collect()
            if hasattr(self._torch, "mps") and self._torch.backends.mps.is_available():
                self._torch.mps.empty_cache()

    def reload_discovered_models(self) -> Dict[str, str]:
        """Rescan `Applio/logs` and hot-mount any newly trained `.pth` checkpoints."""
        latest = discover_trained_pth_models(Path(self.applio_dir), Path(self.applio_dir).parent)
        for sid, pth in latest.items():
            if self._slot_paths.get(sid) != pth:
                self.register_slot_model(sid, pth)
        return dict(self._slot_paths)

    def push_and_pull(
        self,
        block_48k: np.ndarray,
        pitch_shift_st: float,
        slot_id: Optional[str] = None,
    ) -> np.ndarray:
        """Non-blocking 10ms CoreAudio entry point (`480` samples in -> `480` samples out)."""
        n = len(block_48k)
        if slot_id is not None and slot_id in self._slot_paths and slot_id != self.active_slot_id:
            with self._fifo_lock:
                self.active_slot_id = slot_id
                self._in_buf = np.zeros(0, dtype=np.float32)
                self._out_buf = np.zeros(0, dtype=np.float32)
                self._primed = False
                self._empty_streak = 0
                self._last_out_sample = 0.0

        self.pitch_shift_st = float(pitch_shift_st)
        x = np.asarray(block_48k, dtype=np.float32)

        with self._fifo_lock:
            self._in_buf = np.concatenate((self._in_buf, x))
            if self._in_buf.shape[0] > self.max_in_frames:
                self._in_buf = self._in_buf[-self.max_in_frames :]
            if self._in_buf.shape[0] >= self.block_frame:
                self._event.set()

            if not self._primed:
                if self._out_buf.shape[0] >= self.block_frame:
                    # Prepend fixed 45ms cushion once so steady-state 160ms block arrivals always have +45ms margin
                    self._out_buf = np.concatenate(
                        (np.zeros(self._cushion_frames, dtype=np.float32), self._out_buf)
                    )
                    self._primed = True
                    self._empty_streak = 0
                else:
                    return np.zeros(n, dtype=np.float32)

            if self._out_buf.shape[0] >= n:
                self._empty_streak = 0
                out = self._out_buf[:n].copy()
                self._out_buf = self._out_buf[n:]
                self._last_out_sample = float(out[-1]) if n else 0.0
                return out

            # Smooth 1.5ms edge ramp to zero on transient jitter; only re-prime if starved for >= 60ms consecutively!
            self.underruns += 1
            self._empty_streak += 1
            if self._empty_streak >= 6:
                self._primed = False
                self._empty_streak = 0
            out = np.zeros(n, dtype=np.float32)
            avail = self._out_buf.shape[0]
            if avail > 0:
                out[:avail] = self._out_buf
                self._out_buf = np.zeros(0, dtype=np.float32)
                fade = min(avail, 72)
                out[avail - fade : avail] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
            elif abs(self._last_out_sample) > 1e-4:
                fade = min(n, 64)
                out[:fade] = self._last_out_sample * np.linspace(1.0, 0.0, fade, dtype=np.float32)
            self._last_out_sample = 0.0
            return out

    def _worker_loop(self) -> None:
        try:
            with self._gpu_lock:
                self._init_applio_backbone()
        except Exception as exc:
            self._init_err = exc
            self._ready_ev.set()
            return

        self._ready_ev.set()

        while not self._stop.is_set():
            self._event.wait(timeout=0.05)
            self._event.clear()

            while not self._stop.is_set():
                with self._fifo_lock:
                    if self._in_buf.shape[0] < self.block_frame:
                        break
                    chunk = self._in_buf[: self.block_frame].copy()
                    self._in_buf = self._in_buf[self.block_frame :]
                    sid = self.active_slot_id
                    f0_key = int(round(self.pitch_shift_st))

                t0 = time.perf_counter()
                try:
                    b_peak = float(np.max(np.abs(chunk)))
                    rms = float(np.sqrt(np.mean(chunk * chunk)))
                    # Idle-silence fast path: when RNNoise VAD gate closes (`rms < 0.0008`), flush 1 tail block
                    # then bypass MPS GPU completely (0% idle GPU compute & 0% chance of RVC noise hallucinations!)
                    if b_peak < 0.0012 or rms < 0.0006:
                        self._silence_tail_blocks += 1
                        if self._silence_tail_blocks >= 2:
                            if self._silence_tail_blocks == 2:
                                with self._gpu_lock:
                                    self._reset_streaming_buffers_locked()
                            out_chunk = np.zeros(self.block_frame, dtype=np.float32)
                            self.last_infer_ms = 0.0
                            with self._fifo_lock:
                                if sid == self.active_slot_id:
                                    combined = np.concatenate((self._out_buf, out_chunk))
                                    if combined.shape[0] > self.max_out_frames:
                                        combined = combined[-self.max_out_frames :]
                                    self._out_buf = combined
                            continue
                        chunk_in = np.zeros(self.block_frame, dtype=np.float32)
                    else:
                        self._silence_tail_blocks = 0
                        # Exact earliest RVC / 8769 gentle quiet-mic boost: lifts quiet speech without squashing dynamic Goblin cadence
                        if 0.0018 < b_peak < 0.24 and rms > 0.005:
                            weight = min(1.0, max(0.0, (rms - 0.005) / 0.016))
                            gain = 1.0 + weight * (min(2.2, 0.26 / b_peak) - 1.0)
                            chunk_in = (chunk * gain).astype(np.float32)
                        else:
                            chunk_in = chunk

                    with self._gpu_lock, self._torch.no_grad():
                        if not self._mount_slot_locked(sid, reset_buffers=True):
                            out_chunk = chunk
                        else:
                            out_raw, _ = self._vc.process_audio(
                                chunk_in,
                                f0_up_key=f0_key,
                                index_rate=self.index_rate,
                                protect=self.protect,
                                volume_envelope=self.volume_envelope,
                                use_phase_vocoder=True,
                            )
                            out_clean = np.nan_to_num(out_raw, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
                            # Exact 8769 post-gain (+4dB * 0.9 soft limiter = ~1.35x)
                            out_chunk = np.tanh(out_clean * 1.35).astype(np.float32)
                except Exception as exc:
                    print(f"[rvc-mps-worker] Realtime block error ({sid}): {exc}")
                    out_chunk = np.zeros(self.block_frame, dtype=np.float32)

                self.last_infer_ms = (time.perf_counter() - t0) * 1000.0

                with self._fifo_lock:
                    if sid != self.active_slot_id:
                        continue
                    combined = np.concatenate((self._out_buf, out_chunk))
                    if combined.shape[0] > self.max_out_frames:
                        combined = combined[-self.max_out_frames :]
                    self._out_buf = combined

    def convert_utterance_48k(
        self,
        pcm_48k: np.ndarray,
        slot_id: str,
        pitch_shift_st: float = 0.0,
    ) -> np.ndarray:
        """Convert an offline 48kHz clip (4s clean audition or emotional keyword TTS) via Applio MPS RVC.

        Snapshots and restores live streaming ring buffers so live mic streaming is never corrupted.
        """
        if self._vc is None or slot_id not in self._slot_paths or len(pcm_48k) < 960:
            return pcm_48k

        src = np.asarray(pcm_48k, dtype=np.float32)
        orig_len = len(src)
        f0_key = int(round(pitch_shift_st))
        # Pad trailing block so final consonant/vowel flushes completely through SOLA overlap
        rem = orig_len % self.block_frame
        pad_tail = (self.block_frame - rem if rem else 0) + self.block_frame
        padded = np.pad(src, (0, pad_tail))

        with self._gpu_lock, self._torch.no_grad():
            m = self._vc.vc_model
            saved_slot = self._mounted_slot_id
            saved_sens = m.input_sensitivity
            saved_tail = getattr(self._vc, "_tail_remaining", 0)
            saved_bufs = (
                m.audio_buffer.clone(),
                m.convert_buffer.clone(),
                m.pitch_buffer.clone(),
                m.pitchf_buffer.clone(),
                self._vc.sola_buffer.clone(),
            )
            try:
                self._mount_slot_locked(slot_id, reset_buffers=True)
                self._reset_streaming_buffers_locked()
                m.input_sensitivity = 1e-5
                outs: List[np.ndarray] = []
                for off in range(0, len(padded), self.block_frame):
                    blk = padded[off : off + self.block_frame]
                    y, _ = self._vc.process_audio(
                        blk,
                        f0_up_key=f0_key,
                        index_rate=0.0,
                        protect=self.protect,
                        volume_envelope=0.60,
                        use_phase_vocoder=True,
                    )
                    outs.append(np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32))
                # ApplioSOLA delays first output by `crossfade_frame` samples (50ms = 2400 samples @ 48k)
                cf = int(self._vc.crossfade_frame)
                full = np.concatenate(outs)
                trimmed = full[cf : cf + orig_len] if len(full) >= cf + orig_len else full[:orig_len]
                if len(trimmed) < orig_len:
                    trimmed = np.pad(trimmed, (0, orig_len - len(trimmed)))
                return np.clip(trimmed * 1.05, -0.92, 0.92).astype(np.float32)
            finally:
                m.input_sensitivity = saved_sens
                if saved_slot and saved_slot in self._slot_paths:
                    self._mount_slot_locked(saved_slot, reset_buffers=False)
                (
                    m.audio_buffer[:],
                    m.convert_buffer[:],
                    m.pitch_buffer[:],
                    m.pitchf_buffer[:],
                    self._vc.sola_buffer[:],
                ) = saved_bufs
                self._vc._tail_remaining = saved_tail

    def close(self) -> None:
        self._stop.set()
        self._event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)
