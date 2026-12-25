"""On-device <95ms real-time streaming audio pipeline for Khadas Edge2.

Architecture:
1. Same-Gender Age-Tier Presets (eliminates synthetic cross-gender phase-vocoder artifacts):
   - Female Bank (`gender_bank="female"`):
     * `girl_young`   : 少女 · 青年女孩 (+2.2st, formant 1.08, airy 3.6kHz brightness)
     * `woman_middle` : 熟女 · 中年妇女 (-1.6st, formant 0.94, warm 210Hz alto chest)
     * `woman_elder`  : 老妪 · 老年女人 (-2.8st, formant 0.90, 1.65kHz dry resonance + 5.2Hz vocal tremor)
   - Male Bank (`gender_bank="male"`):
     * `man_young`    : 少年 · 青年男生 (+2.0st, formant 1.07, crisp 3.2kHz clarity)
     * `man_middle`   : 叔音 · 中年男人 (-1.5st, formant 0.94, rich 145Hz chest + 2.8kHz presence)
     * `man_elder`    : 老者 · 老年男人 (-2.6st, formant 0.90, 1.45kHz woody resonance + 5.0Hz vocal tremor)
2. Character & Singing Presets:
   - `frost_deathlord`: 巫妖王 · 冰冠双魂 (Blizzard commit 47ab510 recipe: -0.35st dual-soul + 150Hz chest + 3.5kHz clarity)
   - `goblin`         : 地精 · 尖利嘶哑狡猾 (BV17X4y1V7PD profile: 340Hz cut, 1.15k/2.38k dual bark + 44Hz throat rasp)
   - `pop_harmony`    : 豪华和声 Pop 歌手 (YIN F0 melody lock + 3-voice Pop harmony)
3. `custom_forged`    : ElevenLabs 自捏声线 (8766-style explicit gender Voice Design + both <20ms acoustic fit & cloud STS stream)
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np

from edge.rubberband_shifter import RubberBandStream

try:
    from pyrnnoise import RNNoise as _PyrnnoiseEngine
except Exception:  # pragma: no cover - optional fallback when pyrnnoise is absent
    _PyrnnoiseEngine = None  # type: ignore[assignment]


# Deterministic, microphone-invariant semitone transposition table (`f0_up_key`) for neural RVC v2 slots.
# Indexed by `speaker_profile` ("female" ~210Hz | "male" ~125Hz) -> `slot_id`.
# Prevents wireless/phone/Bluetooth mics from misdetecting speaker F0 (e.g. 159Hz instead of 210Hz)
# and drifting character pitch into shrill or inconsistent registers across different input devices.
DETERMINISTIC_RVC_SEMITONES: Dict[str, Dict[str, int]] = {
    "female": {
        "husband_custom": -10,   # 北欧式的简单 (8769 golden benchmark: -10st from ~210Hz -> ~118Hz)
        "frost_deathlord": -10,  # 巫妖王 · 冰冠双魂 (lich_king_30e_330s.pth ~118Hz)
        "man_elder": -8,         # 老者 · 沧桑老头 (man_elder_25e_225s.pth ~132Hz 沉稳老年男声)
        "man_middle": -11,       # 中年 · 冷峻低沉男 (man_middle_30e_420s.pth 实测 110.9Hz)
        "man_young": 2,          # 少年 · 清澈正太 (man_young_30e_360s.pth 实测 233.6Hz)
        "goblin_male": 7,        # 男地精 (goblin_20e_160s.pth 1.5-4kHz 49.6% 原版尖利鼻音区)
        "goblin_female": 10,     # 女地精 (~374Hz 纯音高上移，不加额外 EQ 染色)
        "girl_young": 6,         # 少女 · 萝莉音 (girl_young_30e_420s.pth 实测 304.9Hz)
        "woman_middle": 1,       # 熟女 · 御姐音 (woman_middle_30e_420s.pth 实测 231.5Hz)
        "woman_elder": -1,       # 老妪 · 慈祥老奶 (woman_elder_30e_510s.pth 实测 193.5Hz)
    },
    "male": {
        "husband_custom": 0,
        "frost_deathlord": -1,
        "man_elder": 1,
        "man_middle": -2,
        "man_young": 11,
        "goblin_male": 11,
        "goblin_female": 13,
        "girl_young": 12,
        "woman_middle": 10,
        "woman_elder": 7,
    },
}


class RealtimeRnnoiseVad:
    """Real-time 48kHz RNNoise neural denoiser + hysteresis speech VAD gate.

    Eliminates RVC `ContentVec` phonetic hallucinations ("人物胡言乱语") during ambient noise,
    breathing, keyboard clicks, and wireless mic hiss, while preserving:
    - Crisp Chinese unvoiced initials (`s/sh/x/q/t/k`) via subtle dry-air blend during active speech,
    - Sustained sung vowels (via harmonic periodicity hold so RNNoise never fades out long notes).
    """

    def __init__(self, sample_rate: int = 48000) -> None:
        self.sr = sample_rate
        self._rnn = _PyrnnoiseEngine(sample_rate=sample_rate) if (_PyrnnoiseEngine is not None and sample_rate == 48000) else None
        self._rem = np.zeros(0, dtype=np.float32)
        self.last_vad_prob: float = 0.0
        self._hangover_blocks: int = 0
        self._speech_env: float = 0.0

    def reset(self) -> None:
        self._rem = np.zeros(0, dtype=np.float32)
        self.last_vad_prob = 0.0
        self._hangover_blocks = 0
        self._speech_env = 0.0

    def process(
        self,
        x_hp: np.ndarray,
        enabled: bool = False,
        periodic_voiced: bool = False,
    ) -> tuple[np.ndarray, float, bool]:
        """Return `(speech_48k, speech_gate_env, is_speaking)` matching `len(x_hp)`.

        - `enabled=False` (实时降噪: 关闭): 100% raw unmodified `x_hp` waveform during speech (preserving full vocal rasp,
          throat grit & sibilants), while still using RNNoise VAD probability purely as a non-speech silence detector so
          idle background hiss never triggers RVC "胡言乱语".
        - `enabled=True` (实时降噪: 开启): Applies RNNoise neural waveform noise subtraction during speech + strict VAD gate.
        """
        n = len(x_hp)
        if n == 0:
            return x_hp, 0.0, False
        raw_rms = float(np.sqrt(np.mean(x_hp * x_hp)) + 1e-8)

        denoised = x_hp
        vad_prob = 0.0
        if self._rnn is not None:
            buf = np.concatenate((self._rem, x_hp)) if len(self._rem) else x_hp
            n_full = (len(buf) // 480) * 480
            if n_full > 0:
                head = buf[:n_full]
                self._rem = buf[n_full:].copy()
                i16 = np.clip(head * 32767.0, -32768.0, 32767.0).astype(np.int16)[None, :]
                probs: List[float] = []
                outs: List[np.ndarray] = []
                for p_arr, out_i16 in self._rnn.denoise_chunk(i16):
                    probs.append(float(np.asarray(p_arr).reshape(-1)[0]))
                    if enabled:
                        outs.append(out_i16[0].astype(np.float32) / 32768.0)
                if probs:
                    vad_prob = max(probs)
                if enabled and outs:
                    rnn_out = np.concatenate(outs)
                    if len(rnn_out) == n:
                        denoised = rnn_out
                    elif len(rnn_out) > n:
                        denoised = rnn_out[-n:]
                    else:
                        denoised = np.concatenate((x_hp[: n - len(rnn_out)], rnn_out))
            else:
                self._rem = buf.copy()
                vad_prob = self.last_vad_prob
        else:
            vad_prob = 1.0 if raw_rms >= 0.010 else 0.0

        self.last_vad_prob = vad_prob
        den_rms = float(np.sqrt(np.mean(denoised * denoised)) + 1e-8) if enabled else raw_rms

        if enabled:
            # Strict neural speech gate + RNNoise waveform subtraction for noisy rooms
            voice_detected = (
                (vad_prob >= 0.44 and den_rms >= 0.0018)
                or (vad_prob >= 0.30 and den_rms >= 0.0055)
                or periodic_voiced
            )
            hangover_len = 24
        else:
            # Denoise OFF: pure raw waveform passthrough on any speech; only gate idle background noise floor
            voice_detected = (
                (vad_prob >= 0.28 and raw_rms >= 0.0025)
                or raw_rms >= 0.012
                or periodic_voiced
            )
            hangover_len = 26

        if voice_detected:
            self._hangover_blocks = hangover_len
        elif self._hangover_blocks > 0:
            self._hangover_blocks -= max(1, n // 480)

        is_speaking = voice_detected or (self._hangover_blocks > 0 and raw_rms >= 0.0016)
        target_env = 1.0 if is_speaking else 0.0
        alpha = 0.78 if target_env > self._speech_env else 0.24
        prev_env = self._speech_env
        self._speech_env = (1.0 - alpha) * prev_env + alpha * target_env
        if self._speech_env < 0.015 and not is_speaking:
            self._speech_env = 0.0

        if not enabled:
            # 100% untouched dry voice waveform during speech (zero RNNoise rasp/sibilant loss!)
            clean_blend = x_hp
        elif periodic_voiced and den_rms < 0.65 * raw_rms:
            clean_blend = (0.35 * denoised + 0.65 * x_hp).astype(np.float32)
        elif is_speaking:
            clean_blend = (0.78 * denoised + 0.22 * x_hp).astype(np.float32)
        else:
            clean_blend = denoised

        if prev_env == 0.0 and self._speech_env == 0.0:
            return np.zeros(n, dtype=np.float32), 0.0, False

        ramp = np.linspace(prev_env, self._speech_env, n, dtype=np.float32)
        return (clean_blend * ramp).astype(np.float32), self._speech_env, is_speaking


def estimate_f0_yin(
    x: np.ndarray,
    sr: int = 12000,
    fmin: float = 80.0,
    fmax: float = 340.0,
    threshold: float = 0.22,
) -> float:
    """Vectorized YIN CMNDF fundamental frequency estimator.

    Prevents the classic autocorrelation `argmax` octave-doubling / F1-formant bug
    (which previously false-locked a ~193Hz female voice to 386.8Hz).
    """
    n = len(x)
    tau_min = max(2, int(sr / fmax))
    tau_max = min(n // 2, int(sr / fmin))
    if tau_max <= tau_min + 2:
        return 0.0
    rms = float(np.sqrt(np.mean(x * x)))
    if rms < 0.006:
        return 0.0

    # Compute squared difference d(tau) = sum_{j=0}^{W-1} (x[j] - x[j+tau])^2 via FFT
    w = n - tau_max
    x0 = x[:w].astype(np.float64)
    xf = x.astype(np.float64)
    fft_len = 1 << (n * 2 - 1).bit_length()
    X0 = np.fft.rfft(x0, n=fft_len)
    XF = np.fft.rfft(xf, n=fft_len)
    corr = np.fft.irfft(np.conj(X0) * XF, n=fft_len)[: tau_max + 1]

    e0 = float(np.dot(x0, x0))
    csum = np.concatenate(([0.0], np.cumsum(xf * xf)))
    etau = csum[w : w + tau_max + 1] - csum[: tau_max + 1]
    d = np.maximum(0.0, e0 + etau - 2.0 * corr)

    # Cumulative Mean Normalized Difference Function d'(tau)
    cmndf = np.ones(tau_max + 1, dtype=np.float64)
    running_sum = np.cumsum(d[1:])
    taus = np.arange(1, tau_max + 1, dtype=np.float64)
    valid = running_sum > 1e-12
    cmndf[1:][valid] = d[1:][valid] * taus[valid] / running_sum[valid]

    # Pick FIRST local minimum below threshold in [tau_min, tau_max) -> true fundamental T0!
    best_tau = -1
    for tau in range(tau_min, tau_max):
        if cmndf[tau] < threshold and cmndf[tau] <= cmndf[tau + 1]:
            best_tau = tau
            break
    if best_tau < 0:
        seg = cmndf[tau_min:tau_max]
        idx = int(np.argmin(seg))
        if seg[idx] > 0.42:
            return 0.0
        best_tau = tau_min + idx

    # Parabolic refinement around best_tau
    if 1 <= best_tau < tau_max:
        y0, y1, y2 = cmndf[best_tau - 1], cmndf[best_tau], cmndf[best_tau + 1]
        denom = 2.0 * (2.0 * y1 - y0 - y2)
        if abs(denom) > 1e-9:
            best_tau_f = best_tau + float(np.clip((y0 - y2) / denom, -0.5, 0.5))
        else:
            best_tau_f = float(best_tau)
    else:
        best_tau_f = float(best_tau)

    return float(sr / max(best_tau_f, 1.0))


@dataclass
class VoiceSlot:
    slot_id: str
    name: str
    gender_group: str = "shared"     # "female" | "male" | "shared"
    pitch_semitones: float = 0.0
    male_pitch_semitones: Optional[float] = None  # Override when speaker gender_bank == "male"
    target_f0_hz: float = 0.0
    formant_scale: float = 1.0
    sub_octave_mix: float = 0.0
    harmony_mix: float = 0.0
    nasal_peak_hz: float = 0.0
    body_hz: float = 0.0
    body_gain_db: float = 0.0
    presence_hz: float = 0.0
    presence_gain_db: float = 0.0
    lowpass_hz: float = 0.0
    chest_cut_hz: float = 95.0
    rasp_drive: float = 0.0          # >0 enables Goblin creaky vocal-fry rasp modulation
    age_tremor: float = 0.0          # >0 enables elderly physiological ~5.1Hz vocal tremor
    reverb_wet: float = 0.0
    transient_boost: float = 0.0
    elevenlabs_voice_id: str = ""
    target_gender: str = ""
    onnx_model_path: Optional[str] = None
    laugh_clips: Dict[str, np.ndarray] = field(default_factory=dict)


DEFAULT_SLOTS: Dict[str, VoiceSlot] = {
    # --- Female Same-Gender Age Tiers ---
    "girl_young": VoiceSlot(
        slot_id="girl_young",
        name="少女 · 萝莉音",
        gender_group="female",
        pitch_semitones=2.2,
        formant_scale=1.08,
        chest_cut_hz=135.0,
        body_hz=240.0,
        body_gain_db=-1.5,
        presence_hz=3600.0,
        presence_gain_db=3.5,
        reverb_wet=0.0,
        transient_boost=0.0,
    ),
    "woman_middle": VoiceSlot(
        slot_id="woman_middle",
        name="熟女 · 御姐音",
        gender_group="female",
        pitch_semitones=-1.6,
        formant_scale=0.94,
        chest_cut_hz=85.0,
        body_hz=210.0,
        body_gain_db=3.2,
        presence_hz=4200.0,
        presence_gain_db=-2.0,
        reverb_wet=0.0,
        transient_boost=0.0,
    ),
    "woman_elder": VoiceSlot(
        slot_id="woman_elder",
        name="老妪 · 慈祥老奶",
        gender_group="female",
        pitch_semitones=-2.8,
        formant_scale=0.90,
        chest_cut_hz=160.0,
        body_hz=1650.0,
        body_gain_db=3.5,
        lowpass_hz=4200.0,
        age_tremor=0.36,
        reverb_wet=0.0,
        transient_boost=0.0,
    ),
    # --- Male Same-Gender Age Tiers ---
    "man_young": VoiceSlot(
        slot_id="man_young",
        name="少年 · 清澈正太",
        gender_group="male",
        pitch_semitones=2.0,
        formant_scale=1.07,
        chest_cut_hz=115.0,
        presence_hz=3200.0,
        presence_gain_db=3.2,
        reverb_wet=0.0,
        transient_boost=0.0,
    ),
    "man_middle": VoiceSlot(
        slot_id="man_middle",
        name="中年 · 冷峻低沉男",
        gender_group="male",
        pitch_semitones=-1.5,
        formant_scale=0.94,
        chest_cut_hz=70.0,
        body_hz=145.0,
        body_gain_db=3.5,
        presence_hz=2800.0,
        presence_gain_db=2.0,
        reverb_wet=0.0,
        transient_boost=0.0,
    ),
    "man_elder": VoiceSlot(
        slot_id="man_elder",
        name="老者 · 沧桑老头",
        gender_group="male",
        pitch_semitones=-2.6,
        formant_scale=0.90,
        chest_cut_hz=125.0,
        body_hz=1450.0,
        body_gain_db=3.5,
        lowpass_hz=4000.0,
        age_tremor=0.38,
        reverb_wet=0.0,
        transient_boost=0.0,
    ),
    # --- Character, Singing & Custom ElevenLabs Slots ---
    "frost_deathlord": VoiceSlot(
        slot_id="frost_deathlord",
        name="巫妖王 · 冰冠双魂",
        gender_group="male",
        pitch_semitones=-6.5,
        male_pitch_semitones=-2.4,
        formant_scale=0.82,
        sub_octave_mix=0.28,  # Exact user-approved commit 47ab510 dual-soul recipe!
        chest_cut_hz=75.0,
        reverb_wet=0.0,
        transient_boost=0.0,
    ),
    "goblin": VoiceSlot(
        slot_id="goblin",
        name="地精 · 尖利嘶哑狡猾",
        gender_group="shared",
        pitch_semitones=5.2,
        male_pitch_semitones=8.2,
        formant_scale=1.24,
        chest_cut_hz=340.0,   # Matches BV17X4y1V7PD (<3% energy below 300Hz)
        body_hz=1150.0,       # Pharyngeal constriction resonance (300-1.5kHz = 45.6%)
        body_gain_db=5.5,
        nasal_peak_hz=2380.0, # Shrill nasal bark (1.5-3.5kHz = 43.8%)
        lowpass_hz=5600.0,    # Tame digital fizz after rasp overdrive
        rasp_drive=0.55,      # Creaky 44Hz arytenoid rasp + asymmetric grit
        reverb_wet=0.02,
        transient_boost=0.18, # Allows B-Box transients without leaking dry female sibilance
    ),
    "pop_harmony": VoiceSlot(
        slot_id="pop_harmony",
        name="豪华和声 Pop 歌手",
        gender_group="shared",
        pitch_semitones=0.0,
        harmony_mix=0.78,
        chest_cut_hz=100.0,
        reverb_wet=0.20,
        transient_boost=0.35,
    ),
    "husband_custom": VoiceSlot(
        slot_id="husband_custom",
        name="🎙️ 专属RVC · 北欧式的简单",
        gender_group="male",
        pitch_semitones=-8.0,
        male_pitch_semitones=-2.0,
        target_f0_hz=132.0 * 2 ** (-2 / 12),
        formant_scale=0.86,
        chest_cut_hz=80.0,
        body_hz=155.0,
        body_gain_db=2.8,
        presence_hz=3000.0,
        presence_gain_db=2.2,
        reverb_wet=0.03,
        transient_boost=0.0,
        onnx_model_path="models/husband_npu16.onnx",
    ),
    "custom_forged": VoiceSlot(
        slot_id="custom_forged",
        name="🎛️ ElevenLabs 自捏声线",
        gender_group="shared",
        pitch_semitones=0.0,
        reverb_wet=0.04,
        transient_boost=0.0,
    ),
}


def _biquad_highpass_coeffs(cutoff_hz: float, sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
    w0 = 2.0 * math.pi * cutoff_hz / sample_rate
    cos_w0 = math.cos(w0)
    alpha = math.sin(w0) / math.sqrt(2.0)
    a0 = 1.0 + alpha
    b = np.array([(1.0 + cos_w0) * 0.5 / a0, -(1.0 + cos_w0) / a0, (1.0 + cos_w0) * 0.5 / a0], dtype=np.float64)
    a = np.array([1.0, -2.0 * cos_w0 / a0, (1.0 - alpha) / a0], dtype=np.float64)
    return b, a


def _biquad_lowpass_coeffs(cutoff_hz: float, sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
    w0 = 2.0 * math.pi * cutoff_hz / sample_rate
    cos_w0 = math.cos(w0)
    alpha = math.sin(w0) / math.sqrt(2.0)
    a0 = 1.0 + alpha
    b = np.array([(1.0 - cos_w0) * 0.5 / a0, (1.0 - cos_w0) / a0, (1.0 - cos_w0) * 0.5 / a0], dtype=np.float64)
    a = np.array([1.0, -2.0 * cos_w0 / a0, (1.0 - alpha) / a0], dtype=np.float64)
    return b, a


def _biquad_peaking_coeffs(center_hz: float, q: float, gain_db: float, sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * center_hz / sample_rate
    alpha = math.sin(w0) / (2.0 * q)
    cos_w0 = math.cos(w0)
    a0 = 1.0 + alpha / A
    b = np.array([1.0 + alpha * A, -2.0 * cos_w0, 1.0 - alpha * A], dtype=np.float64) / a0
    a = np.array([1.0, -2.0 * cos_w0 / a0, (1.0 - alpha / A) / a0], dtype=np.float64)
    return b, a


def _biquad_filter(x: np.ndarray, b: np.ndarray, a: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    try:
        from scipy.signal import lfilter
        y, zf = lfilter(b, a, x, zi=z)
        return y.astype(np.float32), zf
    except ImportError:
        y = np.empty_like(x, dtype=np.float32)
        z0, z1 = float(z[0]), float(z[1])
        b0, b1, b2 = float(b[0]), float(b[1]), float(b[2])
        a1, a2 = float(a[1]), float(a[2])
        for i in range(len(x)):
            xi = float(x[i])
            yi = b0 * xi + z0
            z0 = b1 * xi - a1 * yi + z1
            z1 = b2 * xi - a2 * yi
            y[i] = yi
        return y, np.array([z0, z1], dtype=np.float64)


class BBoxTransientDetector:
    """2ms fast-vs-slow envelope transient detector + >4.5kHz high-pass isolator."""

    def __init__(self, sample_rate: int = 48000, align_delay_samples: int = 0) -> None:
        self.sr = sample_rate
        self._hp_b, self._hp_a = _biquad_highpass_coeffs(4500.0, sample_rate)
        self._hp_zi = np.zeros(2, dtype=np.float64)
        self._fast_env = 0.0
        self._slow_env = 1e-4
        self._delay_line: deque[float] = deque(
            [0.0] * max(0, align_delay_samples),
            maxlen=max(1, align_delay_samples) if align_delay_samples > 0 else None,
        )
        self._align_delay = align_delay_samples

    def process(self, x: np.ndarray) -> tuple[np.ndarray, float]:
        hp, self._hp_zi = _biquad_filter(x, self._hp_b, self._hp_a, self._hp_zi)
        abs_hp = np.abs(hp)
        blk_peak = float(np.max(abs_hp)) if len(abs_hp) else 0.0
        blk_mean = float(np.mean(abs_hp)) if len(abs_hp) else 0.0
        self._fast_env = 0.35 * self._fast_env + 0.65 * blk_peak
        self._slow_env = 0.88 * self._slow_env + 0.12 * max(blk_mean, 1e-5)
        crest = self._fast_env / max(self._slow_env, 1e-4)
        gate = float(np.clip((crest - 2.6) / 3.0, 0.0, 1.0)) if blk_peak > 0.012 else 0.0
        transient_band = (hp * gate).astype(np.float32)

        if self._align_delay <= 0:
            return transient_band, gate

        out = np.empty_like(transient_band)
        for i, sample in enumerate(transient_band):
            out[i] = self._delay_line[0]
            self._delay_line.append(float(sample))
        return out, gate


class IcOocCrossfader:
    """15ms click-free equal-power crossfader between IC (Character) and OOC (Clean Player)."""

    def __init__(self, sample_rate: int = 48000, fade_ms: float = 15.0) -> None:
        self._step = 1.0 / max(1, int(sample_rate * fade_ms / 1000.0))
        self._ic_pos = 1.0
        self.target_ic = True

    def mix(self, ic_audio: np.ndarray, ooc_audio: np.ndarray) -> np.ndarray:
        target = 1.0 if self.target_ic else 0.0
        if abs(self._ic_pos - target) < 1e-6:
            return ic_audio.copy() if target > 0.5 else ooc_audio.copy()

        n = len(ic_audio)
        direction = 1.0 if target > self._ic_pos else -1.0
        end_pos = float(np.clip(self._ic_pos + direction * self._step * n, 0.0, 1.0))
        ramp = np.linspace(self._ic_pos, end_pos, n, endpoint=True, dtype=np.float32)
        self._ic_pos = end_pos
        gain_ic = np.sin(ramp * (0.5 * math.pi))
        gain_ooc = np.cos(ramp * (0.5 * math.pi))
        return (ic_audio * gain_ic + ooc_audio * gain_ooc).astype(np.float32)


class LaughTriggerMixer:
    """Ducks monotonous '哈哈哈' reading and blends in the character's authentic laugh clip."""

    def __init__(self, sample_rate: int = 48000) -> None:
        self.sr = sample_rate
        self._active_clip: Optional[np.ndarray] = None
        self._cursor: int = 0
        self._fade_samples = max(1, int(0.020 * sample_rate))

    @property
    def is_laughing(self) -> bool:
        return self._active_clip is not None and self._cursor < len(self._active_clip)

    def trigger(self, clip: np.ndarray, intensity: float = 1.0) -> None:
        if clip is None or len(clip) == 0:
            return
        scale = float(np.clip(0.65 + 0.5 * intensity, 0.5, 1.25))
        self._active_clip = (clip.astype(np.float32) * scale)
        self._cursor = 0

    def mix(self, base_voice: np.ndarray) -> np.ndarray:
        if not self.is_laughing or self._active_clip is None:
            return base_voice

        n = len(base_voice)
        rem = len(self._active_clip) - self._cursor
        take = min(n, rem)
        laugh_seg = np.zeros(n, dtype=np.float32)
        laugh_seg[:take] = self._active_clip[self._cursor : self._cursor + take]

        env = np.zeros(n, dtype=np.float32)
        for i in range(take):
            pos = self._cursor + i
            dist_end = len(self._active_clip) - 1 - pos
            a = min(1.0, pos / self._fade_samples)
            r = min(1.0, dist_end / self._fade_samples)
            env[i] = min(a, r)

        self._cursor += take
        if self._cursor >= len(self._active_clip):
            self._active_clip = None

        duck_gain = 1.0 - 0.78 * env
        return (base_voice * duck_gain + laugh_seg * env).astype(np.float32)


class StsPlaybackFifo:
    """Lock-free-ish thread-safe PCM playback FIFO for streamed ElevenLabs STS audio."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._chunks: deque[np.ndarray] = deque()
        self._offset: int = 0
        self.busy: bool = False

    def push(self, pcm_48k: np.ndarray) -> None:
        if len(pcm_48k) == 0:
            return
        with self._lock:
            self._chunks.append(np.asarray(pcm_48k, dtype=np.float32))

    def clear(self) -> None:
        with self._lock:
            self._chunks.clear()
            self._offset = 0

    def pop_into(self, n: int) -> tuple[np.ndarray, bool]:
        out = np.zeros(n, dtype=np.float32)
        filled = 0
        with self._lock:
            while filled < n and self._chunks:
                head = self._chunks[0]
                avail = len(head) - self._offset
                take = min(n - filled, avail)
                out[filled : filled + take] = head[self._offset : self._offset + take]
                filled += take
                self._offset += take
                if self._offset >= len(head):
                    self._chunks.popleft()
                    self._offset = 0
        return out, filled > 0


class PopHarmonyEngine:
    """Real-time Speech-to-Singing Engine with YIN F0 lock + 3-voice Pop Harmony."""

    _MELODY_MOTIFS = [
        [64, 67, 69, 67, 65, 64, 62, 60],  # 3-5-6-5-4-3-2-1 (uplifting Pop chorus)
        [69, 67, 64, 67, 69, 72, 71, 69],  # 6-5-3-5-6-1'-7-6 (emotional ballad)
        [60, 64, 67, 72, 71, 67, 69, 64],  # 1-3-5-1'-7-5-6-3 (arpeggio pop hook)
        [67, 69, 72, 69, 67, 64, 65, 67],  # 5-6-1'-6-5-3-4-5 (upbeat R&B/Pop)
    ]

    def __init__(self, sample_rate: int = 48000) -> None:
        self.sr = sample_rate
        self._ring = np.zeros(2048, dtype=np.float32)
        self._lead_shifter = RubberBandStream(sample_rate, finer_r3=False)
        self._third_shifter = RubberBandStream(sample_rate, finer_r3=False)
        self._fifth_shifter = RubberBandStream(sample_rate, finer_r3=False)
        self._smooth_f0 = 195.0
        self._smooth_shift = 0.0
        self._motif_idx = 0
        self._note_idx = 0
        self._note_samples = 0
        self._note_dur_samples = int(0.36 * sample_rate)
        self._silence_blocks = 0
        self._vib_phase = 0.0

    def _estimate_singing_shift(self, x: np.ndarray) -> float:
        n = len(x)
        self._ring = np.roll(self._ring, -n)
        self._ring[-n:] = x
        ds = self._ring[::4]  # 12kHz
        rms = float(np.sqrt(np.mean(ds * ds)))

        if rms < 0.004:
            self._silence_blocks += 1
            if self._silence_blocks == 28:
                self._motif_idx = (self._motif_idx + int(time.time_ns() % 3) + 1) % len(self._MELODY_MOTIFS)
                self._note_idx = 0
                self._note_samples = 0
            return self._smooth_shift

        self._silence_blocks = 0
        self._note_samples += n
        if self._note_samples >= self._note_dur_samples:
            self._note_samples = 0
            self._note_idx = (self._note_idx + 1) % len(self._MELODY_MOTIFS[self._motif_idx])

        f0 = estimate_f0_yin(ds, sr=12000, fmin=72.0, fmax=440.0)
        if f0 > 0.0:
            self._smooth_f0 = 0.82 * self._smooth_f0 + 0.18 * f0

        spoken_midi = 69.0 + 12.0 * math.log2(max(self._smooth_f0, 65.0) / 440.0)
        target_midi = float(self._MELODY_MOTIFS[self._motif_idx][self._note_idx])
        while target_midi - spoken_midi > 9.0:
            target_midi -= 12.0
        while spoken_midi - target_midi > 6.0:
            target_midi += 12.0

        self._vib_phase = (self._vib_phase + 2.0 * math.pi * 5.2 * (n / self.sr)) % (2.0 * math.pi)
        vibrato = 0.18 * math.sin(self._vib_phase)

        target_shift = float(np.clip((target_midi - spoken_midi) + vibrato, -8.0, 10.0))
        self._smooth_shift = 0.78 * self._smooth_shift + 0.22 * target_shift
        return self._smooth_shift

    def process(self, x: np.ndarray, mix: float) -> np.ndarray:
        tune_st = 0.0  # Keep the normalized lead and its original intonation (Dec 24 Khadas baseline).
        lead = self._lead_shifter.process(x, tune_st, formant_scale=1.0)
        third = self._third_shifter.process(x, tune_st + 4.0, formant_scale=1.0)
        fifth = self._fifth_shifter.process(x, tune_st + 7.0, formant_scale=1.0)
        harmony = 0.56 * third + 0.44 * fifth
        return ((1.0 - 0.24 * mix) * lead + (0.58 * mix) * harmony).astype(np.float32)


class SmoothHallReverb:
    """4-tap prime-length modulated reverb with damping (no metallic single-comb ring)."""

    def __init__(self, sample_rate: int = 48000) -> None:
        primes_ms = (29.7, 37.1, 41.9, 53.3)
        self._bufs = [np.zeros(int(sample_rate * ms / 1000.0), dtype=np.float32) for ms in primes_ms]
        self._idxs = [0, 0, 0, 0]
        self._lp = 0.0

    def process(self, x: np.ndarray, wet: float) -> np.ndarray:
        if wet <= 0.01:
            return x
        out = np.empty_like(x)
        g_fb = 0.46
        lp = self._lp
        for i in range(len(x)):
            xi = float(x[i])
            acc = 0.0
            for k in range(4):
                buf = self._bufs[k]
                idx = self._idxs[k]
                d = float(buf[idx])
                acc += d
                buf[idx] = xi + g_fb * d * (1.0 if k % 2 == 0 else -1.0)
                self._idxs[k] = (idx + 1) % len(buf)
            lp = 0.65 * lp + 0.35 * (acc * 0.25)
            out[i] = xi + wet * lp
        self._lp = lp
        return out


class EdgeVoicePipeline:
    """Unified <95ms streaming audio graph running on Khadas Edge2."""

    def __init__(
        self,
        sample_rate: int = 48000,
        vc_align_delay_samples: int = 0,
        vc_fn: Optional[Callable[..., np.ndarray]] = None,
    ) -> None:
        self.sr = sample_rate
        self.slots: Dict[str, VoiceSlot] = {
            k: VoiceSlot(**{**v.__dict__, "laugh_clips": dict(v.laugh_clips)})
            for k, v in DEFAULT_SLOTS.items()
        }
        self.gender_bank: str = "female"   # "female" (少女/熟女/老妪) | "male" (少年/叔音/老者)
        self.speaker_profile: str = "female"  # "female" (~210Hz) | "male" (~125Hz): locks cross-mic consistent pitch!
        self.denoise_enabled: bool = False    # Standalone RNNoise waveform denoise toggle (OFF = 100% raw vocal rasp into RVC)
        self.rnnoise_vad = RealtimeRnnoiseVad(sample_rate)
        self.active_slot_id: str = "girl_young"
        self._dsp_lock = threading.RLock()
        self.custom_sts_enabled: bool = False  # True = stream utterances through ElevenLabs STS
        self.neural_slots: set[str] = set()    # Slots backed by real RK3588 NPU RVC models
        self.denoise_strength: float = 0.94
        self.gate_floor_linear: float = 10.0 ** (-48.0 / 20.0)
        self.input_preamp: float = 1.8
        self.output_gain: float = 0.65
        self._gate_env: float = 0.0
        self._quiet_gain = 1.0
        self.speaker_f0_hz: float = 0.0
        self.speaker_gender: str = "检测中"
        self.applied_shift_st: float = 0.0
        self._f0_ring = np.zeros(2048, dtype=np.float32)
        self._rasp_phase: float = 0.0
        self._tremor_phase: float = 0.0

        self.bbox = BBoxTransientDetector(sample_rate, align_delay_samples=vc_align_delay_samples)
        self.crossfader = IcOocCrossfader(sample_rate, fade_ms=15.0)
        self.laugh_mixer = LaughTriggerMixer(sample_rate)
        self.sts_fifo = StsPlaybackFifo()
        self.pitch_shifter = RubberBandStream(sample_rate, finer_r3=False)
        self.lich_soul_shifter = RubberBandStream(sample_rate, finer_r3=False)
        self.pop_harmony = PopHarmonyEngine(sample_rate)
        self.hall_reverb = SmoothHallReverb(sample_rate)
        self._vc_fn = vc_fn

        # VAD buffer for ElevenLabs phrase-level STS streaming
        self._sts_utt_chunks: List[np.ndarray] = []
        self._sts_silence_blocks: int = 0
        self.on_sts_utterance: Optional[Callable[[np.ndarray, str], None]] = None

        # Two-option Emotion Mode (`emotion_enabled`: False = 没情感·实时变声/唱歌, True = 有情感·全量 8766 ASR->情绪演绎->TTS)
        self.emotion_enabled: bool = False
        self.emotion_slider: int = 0
        self._emo_utt_chunks: List[np.ndarray] = []
        self._emo_silence_blocks: int = 0
        self.on_emotion_utterance: Optional[Callable[[np.ndarray, int], None]] = None
        self.last_block_has_event_audio: bool = False
        self.suppress_vad_when_playing_speakers: bool = False

        # Smooth TRPG Wound Voice acoustic modulation state (HP/SAN -> click-free interpolation)
        self._target_wound_pitch: float = 0.0
        self._target_wound_tremor: float = 0.0
        self._target_wound_reverb: float = 0.0
        self._cur_wound_pitch: float = 0.0
        self._cur_wound_tremor: float = 0.0
        self._cur_wound_reverb: float = 0.0

        # Sub-70Hz DC & breath-plosive P-pop isolator + smooth loud-input AGC envelope
        self._dc_hp_b, self._dc_hp_a = _biquad_highpass_coeffs(70.0, sample_rate)
        self._dc_hp_zi = np.zeros(2, dtype=np.float64)
        self._in_peak_env: float = 0.15

        # Dynamic >2.5kHz De-Esser / Anti-Resonance Limiter + 7.4kHz harsh-oscillation roll-off
        self._deess_hp_b, self._deess_hp_a = _biquad_highpass_coeffs(2500.0, sample_rate)
        self._deess_zi = np.zeros(2, dtype=np.float64)
        self._deess_gain: float = 1.0
        self._soft_b, self._soft_a = _biquad_peaking_coeffs(3600., .95, -2.4, sample_rate)
        self._soft_zi = np.zeros(2, dtype=np.float64)
        self._air_lp_b, self._air_lp_a = _biquad_lowpass_coeffs(7400.0, sample_rate)
        self._air_lp_zi = np.zeros(2, dtype=np.float64)

        # Biquad filter states
        self._chest_zi = np.zeros(2, dtype=np.float64)
        self._body_zi = np.zeros(2, dtype=np.float64)
        self._pres_zi = np.zeros(2, dtype=np.float64)
        self._nasal_zi = np.zeros(2, dtype=np.float64)
        self._lp_zi = np.zeros(2, dtype=np.float64)
        self._lich_chest_zi = np.zeros(2, dtype=np.float64)
        self._lich_pres_zi = np.zeros(2, dtype=np.float64)
        self._inject_demo_laugh_clips()
        self._laugh_eq: dict = {}
        self._eq_slot: Optional[str] = None
        self._registers = dict(
            girl_young=240,
            woman_middle=214,
            woman_elder=190,
            man_young=164,
            man_middle=137,
            man_elder=151,
            frost_deathlord=111,
            goblin=325,
            pop_harmony=207,
            husband_custom=132 * 2 ** (-2 / 12),
        )
        # Natural RVC v2 training F0 centers (Hz) for melody-preserving neural semitone transposition
        self._rvc_registers = dict(
            goblin=296.0,
            husband_custom=120.0 * 2 ** (-2 / 12),
            frost_deathlord=120.0,
            girl_young=304.9,
            woman_middle=231.5,
            woman_elder=193.5,
            man_young=233.6,
            man_middle=110.9,
            man_elder=175.2,
        )
        self._speaker_base_frames: deque[float] = deque(maxlen=240)
        self._rvc_locked_keys: Dict[str, int] = {}
        self._pitch_frames: deque[float] = deque(maxlen=21)
        self._pitch_gap = 0
        self._last_voice: Optional[VoiceSlot] = None
        self._shift: Optional[float] = None
        self._window = np.hanning(480)
        self._edges = np.array([1, 3, 5, 8, 12, 16, 21, 27, 34, 42, 52, 65, 81])
        self._centers = (self._edges[:-1] + self._edges[1:]) * 0.5
        self._ref_ids: dict = {}
        for preset in self.slots.values():
            self._profile(preset)

    def _profile(self, slot: VoiceSlot) -> None:
        clip = slot.laugh_clips.get("belly_laugh")
        if clip is None or len(clip) < 24000 or self.sr != 48000:
            return
        frames = clip[: len(clip) // 480 * 480].reshape(-1, 480)
        self._laugh_eq[slot.slot_id] = self._band_energy(frames).mean(axis=0)
        self._ref_ids[slot.slot_id] = id(clip)

    def _band_energy(self, frames: np.ndarray) -> np.ndarray:
        p = np.abs(np.fft.rfft(frames * self._window, axis=-1)) ** 2
        return np.add.reduceat(p, self._edges, axis=-1)[..., :-1]

    def _match_laugh(self, y: np.ndarray, sid: str) -> np.ndarray:
        """Exact Dec 24 Khadas causal minimum-phase spectral envelope matcher calibrated to each slot's laugh baseline."""
        if sid not in self._laugh_eq or len(y) != 480:
            return y
        if self._eq_slot != sid:
            self._eq_slot = sid
            self._eq_energy = None
            self._eq_gain = np.zeros(len(self._centers))
            self._eq_ticks = 0
            self._taps = np.r_[1.0, np.zeros(127)]
            self._tail = np.zeros(127)
        if np.max(np.abs(y)) > 0.019:
            e = self._band_energy(y)
            if e[:7].sum() > 0.6 * e[7:].sum():
                self._eq_energy = e if self._eq_energy is None else 0.96 * self._eq_energy + 0.04 * e
                self._eq_ticks += 1
                if self._eq_ticks % 5 == 0:
                    ref = self._laugh_eq[sid]
                    src = self._eq_energy
                    d = 10.0 * np.log10((ref / ref.sum() + 0.0005) / (src / src.sum() + 0.0005))
                    d = np.convolve(np.pad(d, 1, mode="edge"), [0.18, 0.64, 0.18], "valid")
                    # Preserve full [-9, +7dB] formant sculpting in 100Hz-2.5kHz (F1/F2/F3 character identity),
                    # while capping upper-band (>2.7kHz) boost so loud/high notes never trigger piercing 3-7kHz screech!
                    hi_cap = np.array([7.0, 7.0, 7.0, 7.0, 6.5, 6.0, 5.0, 3.8, 2.0, 0.8, 0.0, -1.0])
                    g = np.minimum(np.clip(0.86 * d, -9.0, 7.0), hi_cap[: len(d)])
                    g -= np.clip(10.0 * np.log10(np.dot(src, 10.0 ** (g / 10.0)) / src.sum()), -2.0, 3.0)
                    self._eq_gain += 0.32 * (g - self._eq_gain)
                    db = np.interp(np.arange(241), np.r_[self._centers, 105], np.r_[self._eq_gain, 0.0])
                    cep = np.fft.irfft(db * np.log(10.0) / 20.0)
                    cep[1:240] *= 2.0
                    cep[241:] = 0.0
                    self._taps = np.fft.irfft(np.exp(np.fft.rfft(cep)))[:128]
        z = np.convolve(y, self._taps)
        z[:127] += self._tail
        self._tail = z[480:].copy()
        return z[:480].astype(np.float32)

    def visible_slots(self) -> List[VoiceSlot]:
        """Return the 3 same-gender age-tier presets for `self.gender_bank` + shared character/custom slots."""
        return [
            s for s in self.slots.values()
            if s.gender_group in (self.gender_bank, "shared")
        ]

    def set_gender_bank(self, bank: str) -> None:
        self.gender_bank = "male" if bank == "male" else "female"
        # Immediately recalculate shared-slot neural transposition (e.g. 女地精 352Hz vs 男地精 296Hz)
        self._rvc_locked_keys.pop("goblin", None)
        cur = self.slots.get(self.active_slot_id)
        if cur is None or cur.gender_group != self.gender_bank:
            self.active_slot_id = "man_young" if self.gender_bank == "male" else "girl_young"

    def set_speaker_profile(self, profile: str) -> None:
        """Explicitly lock speaker baseline ('female' ~210Hz or 'male' ~125Hz) so all microphones produce identical pitch."""
        self.speaker_profile = "male" if str(profile).lower() == "male" else "female"
        self._rvc_locked_keys.clear()
        self._pitch_frames.clear()
        self._shift = None

    def set_denoise_enabled(self, enabled: bool) -> None:
        self.denoise_enabled = bool(enabled)
        self.rnnoise_vad.reset()

    def _inject_demo_laugh_clips(self) -> None:
        """Load real pre-synthesized 48kHz ElevenLabs WAV laugh clips."""
        import os
        import wave

        laugh_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "laughs")
        fallback_map = {
            "girl_young": "gender_swap.wav",
            "woman_middle": "gender_swap.wav",
            "woman_elder": "gender_swap.wav",
            "man_young": "man_young.wav",
            "man_middle": "man_middle.wav",
            "man_elder": "man_elder.wav",
            "husband_custom": "man_middle.wav",
        }
        for sid, slot in self.slots.items():
            wav_p = os.path.join(laugh_dir, f"{sid}.wav")
            if not os.path.exists(wav_p) and sid in fallback_map:
                wav_p = os.path.join(laugh_dir, fallback_map[sid])
            if os.path.exists(wav_p):
                with wave.open(wav_p, "rb") as w:
                    pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
                    slot.laugh_clips["belly_laugh"] = pcm
                continue
            t = np.linspace(0, 0.5, int(self.sr * 0.5), endpoint=False, dtype=np.float32)
            slot.laugh_clips["belly_laugh"] = (0.05 * np.sin(2 * math.pi * 180.0 * t) * np.exp(-5.0 * t)).astype(np.float32)

    @property
    def active_slot(self) -> VoiceSlot:
        return self.slots[self.active_slot_id]

    def set_ic_mode(self, ic_enabled: bool) -> None:
        self.crossfader.target_ic = ic_enabled

    def set_emotion_mode(self, enabled: bool) -> None:
        flag = bool(enabled)
        if not flag and self.emotion_enabled:
            self._emo_utt_chunks = []
            self._emo_silence_blocks = 0
        self.emotion_enabled = flag
        self.emotion_slider = 85 if flag else 0

    def set_emotion_slider(self, slider_pct: int) -> None:
        val = max(0, min(100, int(slider_pct)))
        if val == 0 and self.emotion_slider > 0:
            self._emo_utt_chunks = []
            self._emo_silence_blocks = 0
        self.emotion_slider = val
        self.emotion_enabled = val > 0

    def set_wound_targets(self, pitch_delta_st: float = 0.0, tremor_boost: float = 0.0, reverb_boost: float = 0.0) -> None:
        self._target_wound_pitch = float(np.clip(pitch_delta_st, -1.5, 0.5))
        self._target_wound_tremor = float(np.clip(tremor_boost, 0.0, 0.55))
        self._target_wound_reverb = float(np.clip(reverb_boost, 0.0, 0.25))

    def _step_wound_smoothing(self) -> None:
        alpha = 0.035  # ~280ms smooth glide @ 10ms blocks -> zero clicks on sudden HP/SAN changes
        self._cur_wound_pitch += alpha * (self._target_wound_pitch - self._cur_wound_pitch)
        self._cur_wound_tremor += alpha * (self._target_wound_tremor - self._cur_wound_tremor)
        self._cur_wound_reverb += alpha * (self._target_wound_reverb - self._cur_wound_reverb)

    def trigger_paralinguistic_laugh(self, intensity: float = 0.85) -> bool:
        clips = self.active_slot.laugh_clips
        key = "belly_laugh" if intensity >= 0.7 and "belly_laugh" in clips else next(iter(clips), "")
        if not key:
            return False
        self.laugh_mixer.trigger(clips[key], intensity=intensity)
        return True

    def _denoise_nearfield(self, x: np.ndarray) -> np.ndarray:
        rms = float(np.sqrt(np.mean(x * x)) + 1e-8)
        target_g = (
            1.0
            if rms >= self.gate_floor_linear
            else float(np.clip((rms / self.gate_floor_linear) ** 2.2 * 0.08, 0.015, 0.25))
        )
        # Gentle expansion of low-level room sound, fast recovery for speech.
        quiet = .70 + .30 * min(1., max(0., (rms - .014) / .018))
        self._quiet_gain += (.90 if quiet > self._quiet_gain else .065) * (quiet - self._quiet_gain)
        target_g *= self._quiet_gain
        alpha = 0.55 if target_g > self._gate_env else 0.12
        prev_env = self._gate_env
        self._gate_env = (1.0 - alpha) * prev_env + alpha * target_g
        if abs(self._gate_env - prev_env) > 1e-4 and len(x) > 1:
            env_ramp = np.linspace(prev_env, self._gate_env, len(x), dtype=np.float32)
            return (x * env_ramp).astype(np.float32)
        return (x * self._gate_env).astype(np.float32)

    def _apply_character_fx(self, x: np.ndarray, slot: VoiceSlot, emotion_boost: float) -> np.ndarray:
        eff_tremor = min(0.65, slot.age_tremor + self._cur_wound_tremor)
        eff_reverb = min(0.34, slot.reverb_wet + self._cur_wound_reverb)

        if slot.slot_id in self.neural_slots:
            y = x.copy()
            n = len(y)
            if self._cur_wound_tremor > 0.015:
                t_idx = np.arange(n, dtype=np.float32)
                t_ph = self._tremor_phase + (2.0 * math.pi * 5.3 / self.sr) * t_idx
                y = (y * (1.0 + (0.16 * self._cur_wound_tremor) * np.sin(t_ph))).astype(np.float32)
            if eff_reverb > 0.01:
                y = self.hall_reverb.process(y, min(0.34, eff_reverb * (0.9 + 0.2 * emotion_boost)))
            return (0.92 * np.tanh(y * (1.0 + 0.12 * emotion_boost))).astype(np.float32)

        y = x.copy()
        n = len(y)

        if slot.chest_cut_hz > 65.0:
            cb, ca = _biquad_highpass_coeffs(slot.chest_cut_hz, self.sr)
            y, self._chest_zi = _biquad_filter(y, cb, ca, self._chest_zi)

        if slot.body_hz > 60.0 and abs(slot.body_gain_db) > 0.1:
            bb, ba = _biquad_peaking_coeffs(slot.body_hz, 1.25, slot.body_gain_db, self.sr)
            y, self._body_zi = _biquad_filter(y, bb, ba, self._body_zi)

        if slot.presence_hz > 200.0 and abs(slot.presence_gain_db) > 0.1:
            pb, pa = _biquad_peaking_coeffs(slot.presence_hz, 1.35, slot.presence_gain_db, self.sr)
            y, self._pres_zi = _biquad_filter(y, pb, pa, self._pres_zi)

        if slot.rasp_drive > 0.01:
            # Goblin vocal-fry / creaky arytenoid rasp: 44Hz roughness AM + asymmetric grit overdrive
            t_idx = np.arange(n, dtype=np.float32)
            phases = self._rasp_phase + (2.0 * math.pi * 44.0 / self.sr) * t_idx
            self._rasp_phase = float((phases[-1] + 2.0 * math.pi * 44.0 / self.sr) % (2.0 * math.pi))
            rough_mod = 1.0 - (0.28 * slot.rasp_drive) * (0.5 + 0.5 * np.sin(phases))
            y = y * rough_mod
            # Asymmetric soft tube saturation creates odd+even vocal-fry harmonics ("嘶哑感")
            asym = np.tanh(y * (2.6 + 1.8 * slot.rasp_drive) + 0.14 * np.abs(y))
            y = (0.54 * asym + 0.46 * y).astype(np.float32)

        if slot.nasal_peak_hz > 200.0:
            nb, na = _biquad_peaking_coeffs(slot.nasal_peak_hz, 2.1, 8.5, self.sr)
            y, self._nasal_zi = _biquad_filter(y, nb, na, self._nasal_zi)

        if eff_tremor > 0.01:
            # Elderly / low-SAN physiological ~5.1Hz amplitude shimmer
            t_idx = np.arange(n, dtype=np.float32)
            t_ph = self._tremor_phase + (2.0 * math.pi * 5.1 / self.sr) * t_idx
            shimmer = 1.0 + (0.15 * eff_tremor) * np.sin(t_ph)
            y = (y * shimmer).astype(np.float32)

        if slot.lowpass_hz > 500.0:
            lpb, lpa = _biquad_lowpass_coeffs(slot.lowpass_hz, self.sr)
            y, self._lp_zi = _biquad_filter(y, lpb, lpa, self._lp_zi)

        if slot.sub_octave_mix > 0.01:
            # User-approved commit 47ab510 Blizzard Lich King recipe:
            # crisp 3.5kHz consonant articulation + 150Hz chest resonance + -0.35st dual-soul layer
            pb, pa = _biquad_peaking_coeffs(3500.0, 1.2, 2.0, self.sr)
            y, self._lich_pres_zi = _biquad_filter(y, pb, pa, self._lich_pres_zi)
            lb, la = _biquad_peaking_coeffs(150.0, 1.1, 2.5, self.sr)
            y, self._lich_chest_zi = _biquad_filter(y, lb, la, self._lich_chest_zi)
            soul = self.lich_soul_shifter.process(y, -0.35, formant_scale=0.88)
            y = 0.80 * y + 0.24 * soul

        if eff_reverb > 0.01:
            y = self.hall_reverb.process(y, min(0.34, eff_reverb * (0.9 + 0.2 * emotion_boost)))

        return (0.92 * np.tanh(y * (1.45 + 0.20 * emotion_boost))).astype(np.float32)

    def _update_speaker_f0(self, x: np.ndarray) -> None:
        n = len(x)
        self._f0_ring = np.roll(self._f0_ring, -n)
        self._f0_ring[-n:] = x
        ds = self._f0_ring[::4]  # 12kHz
        f0 = estimate_f0_yin(ds, sr=12000, fmin=72.0, fmax=440.0)
        if 72.0 <= f0 <= 440.0:
            self._pitch_gap = 0
            self._pitch_frames.append(float(f0))
            if 80.0 <= f0 <= 330.0:
                self._speaker_base_frames.append(float(f0))
        else:
            self._pitch_gap += 1
            if self._pitch_gap == 28:
                self._pitch_frames.clear()
                self._shift = None
                self._eq_slot = None
        if f0 > 0.0:
            self.speaker_f0_hz = round(f0 if self.speaker_f0_hz <= 0.0 else (0.80 * self.speaker_f0_hz + 0.20 * f0), 1)
            self.speaker_gender = "女声" if self.speaker_f0_hz >= 170.0 else "男声"

    def target_rvc_f0_hz(self, slot_id: str) -> float:
        """Return target RVC F0 center (Hz), raising `goblin` to 352Hz (+9st from ~210Hz) in female bank."""
        if slot_id == "goblin" and self.gender_bank == "female":
            return 352.0
        if slot_id == "man_elder":
            return 132.0
        return float(self._rvc_registers.get(slot_id, float(self._registers.get(slot_id, 200.0))))

    def compute_neural_rvc_key(self, slot_id: str) -> int:
        """Return deterministic, 100% microphone-invariant integer `f0_up_key` for neural RVC `.pth` slots.

        Uses `self.speaker_profile` ("female" vs "male") rather than noisy live mic YIN F0 estimates,
        guaranteeing identical character pitch and timbre across built-in mics, USB mics, phone mics, and headsets,
        while preserving 100% of sung melody intervals.
        """
        prof = "male" if self.speaker_profile == "male" else "female"
        table = DETERMINISTIC_RVC_SEMITONES[prof]
        if slot_id == "goblin":
            lookup_key = "goblin_female" if self.gender_bank == "female" else "goblin_male"
        else:
            lookup_key = slot_id
        if lookup_key in table:
            return int(table[lookup_key])
        base_hz = 125.0 if prof == "male" else 210.0
        target_hz = self.target_rvc_f0_hz(slot_id)
        return int(round(np.clip(12.0 * math.log2(max(target_hz, 65.0) / base_hz), -12.0, 12.0)))

    def _compute_adaptive_shift(self, slot: VoiceSlot, n_samples: int) -> tuple[float, float]:
        # Exact Dec 24 Khadas cross-speaker register convergence:
        # Regardless of whether speaker is male or female, converges cleanly to the character's target register!
        sid = slot.slot_id
        if sid in self.neural_slots:
            rvc_key = float(self.compute_neural_rvc_key(sid)) + round(self._cur_wound_pitch)
            self.applied_shift_st = round(rvc_key, 2)
            return rvc_key, 1.0
        if self._last_voice is not slot:
            self._last_voice = slot
            self._shift = None
            self._eq_slot = None
            if id(slot.laugh_clips.get("belly_laugh")) != self._ref_ids.get(sid):
                self._profile(slot)
        target = self._registers.get(sid, slot.target_f0_hz)
        base_st = slot.pitch_semitones
        prof_min_hz, prof_max_hz, prof_default_hz = (
            (85.0, 168.0, 125.0) if self.speaker_profile == "male" else (172.0, 275.0, 210.0)
        )
        if target and len(self._pitch_frames) >= 3:
            center = float(np.clip(np.median(self._pitch_frames), prof_min_hz, prof_max_hz))
            goal = max(-20.0, min(22.0, 12.0 * math.log2(target / center)))
            if self._shift is None:
                self._shift = goal
            elif abs(goal - self._shift) > 0.16:
                self._shift += max(-0.85, min(0.85, 0.16 * (goal - self._shift)))
            base_st = self._shift
        elif target:
            ref_hz = float(np.clip(self.speaker_f0_hz, prof_min_hz, prof_max_hz)) if self.speaker_f0_hz >= 72.0 else prof_default_hz
            base_st = max(-20.0, min(22.0, 12.0 * math.log2(target / ref_hz)))

        base_st += self._cur_wound_pitch
        total_tremor = min(0.65, slot.age_tremor + self._cur_wound_tremor)
        if total_tremor > 0.01:
            self._tremor_phase = (self._tremor_phase + 2.0 * math.pi * 5.1 * (n_samples / self.sr)) % (2.0 * math.pi)
            base_st += (0.42 * total_tremor) * math.sin(self._tremor_phase)

        # Cross-gender vocal-tract formant compensation: prevents female formants leaking on male targets (and vice versa)
        eff_formant = slot.formant_scale
        if base_st <= -4.5 and eff_formant > 0.88:
            eff_formant = float(np.clip(2.0 ** (base_st / 24.0), 0.78, 0.88))
        elif base_st >= 4.5 and eff_formant < 1.10 and sid != "goblin":
            eff_formant = float(np.clip(2.0 ** (base_st / 26.0), 1.08, 1.20))

        self.applied_shift_st = round(base_st, 2)
        return base_st, eff_formant

    def _capture_sts_vad(self, clean_ooc: np.ndarray, voice_id: str) -> None:
        rms = float(np.sqrt(np.mean(clean_ooc * clean_ooc)))
        speaking = rms >= (self.gate_floor_linear * 1.15)
        if speaking:
            self._sts_silence_blocks = 0
            if len(self._sts_utt_chunks) < 750:  # Max 7.5s per phrase
                self._sts_utt_chunks.append(clean_ooc.copy())
            if len(self._sts_utt_chunks) >= 750:
                self._flush_sts_utterance(voice_id)
        elif self._sts_utt_chunks:
            self._sts_silence_blocks += 1
            self._sts_utt_chunks.append(clean_ooc.copy())
            if self._sts_silence_blocks >= 34:  # ~340ms natural phrase pause -> stream to ElevenLabs STS!
                self._flush_sts_utterance(voice_id)

    def _flush_sts_utterance(self, voice_id: str) -> None:
        chunks = self._sts_utt_chunks
        self._sts_utt_chunks = []
        self._sts_silence_blocks = 0
        if len(chunks) < 48 or self.on_sts_utterance is None:  # Require >= 0.48s speech
            return
        utt_48k = np.concatenate(chunks)
        if float(np.sqrt(np.mean(utt_48k * utt_48k))) < self.gate_floor_linear * 0.9:
            return
        self.on_sts_utterance(utt_48k, voice_id)

    def _capture_emotion_vad(self, clean_ooc: np.ndarray) -> None:
        rms = float(np.sqrt(np.mean(clean_ooc * clean_ooc)))
        speaking = rms >= (self.gate_floor_linear * 1.12)
        if speaking:
            self._emo_silence_blocks = 0
            if len(self._emo_utt_chunks) < 750:  # Max 7.5s per phrase
                self._emo_utt_chunks.append(clean_ooc.copy())
            if len(self._emo_utt_chunks) >= 750:
                self._flush_emotion_utterance()
        elif self._emo_utt_chunks:
            self._emo_silence_blocks += 1
            self._emo_utt_chunks.append(clean_ooc.copy())
            if self._emo_silence_blocks >= 34:  # ~340ms natural phrase pause
                self._flush_emotion_utterance()

    def _flush_emotion_utterance(self) -> None:
        chunks = self._emo_utt_chunks
        self._emo_utt_chunks = []
        self._emo_silence_blocks = 0
        if len(chunks) < 30 or self.on_emotion_utterance is None:  # >= 0.30s so short "哈哈"/"呜呜" triggers cleanly
            return
        utt_48k = np.concatenate(chunks)
        if float(np.sqrt(np.mean(utt_48k * utt_48k))) < self.gate_floor_linear * 0.85:
            return
        self.on_emotion_utterance(utt_48k, self.emotion_slider)

    def apply_offline_slot_fx(self, pcm_48k: np.ndarray, slot: VoiceSlot) -> np.ndarray:
        """Apply character EQ / tremor / Lich dual-soul / harmony to an entire synthesized clip offline."""
        if len(pcm_48k) == 0:
            return pcm_48k
        y = pcm_48k.astype(np.float32).copy()
        if slot.harmony_mix > 0.01:
            sh3 = RubberBandStream(self.sr, finer_r3=False)
            sh5 = RubberBandStream(self.sr, finer_r3=False)
            out_chunks = []
            for off in range(0, len(y), 480):
                blk = y[off : off + 480]
                if len(blk) < 480:
                    blk = np.pad(blk, (0, 480 - len(blk)))
                h = 0.56 * sh3.process(blk, 4.0, 1.0) + 0.44 * sh5.process(blk, 7.0, 1.0)
                out_chunks.append((1.0 - 0.22 * slot.harmony_mix) * blk + (0.52 * slot.harmony_mix) * h)
            sh3.close()
            sh5.close()
            y = np.concatenate(out_chunks)[: len(pcm_48k)].astype(np.float32)

        if slot.chest_cut_hz > 65.0 and slot.slot_id not in self.neural_slots:
            cb, ca = _biquad_highpass_coeffs(slot.chest_cut_hz, self.sr)
            y, _ = _biquad_filter(y, cb, ca, np.zeros(2, dtype=np.float64))
        if slot.body_hz > 60.0 and abs(slot.body_gain_db) > 0.1 and slot.slot_id not in self.neural_slots:
            bb, ba = _biquad_peaking_coeffs(slot.body_hz, 1.25, slot.body_gain_db, self.sr)
            y, _ = _biquad_filter(y, bb, ba, np.zeros(2, dtype=np.float64))
        if slot.sub_octave_mix > 0.01:
            pb, pa = _biquad_peaking_coeffs(3500.0, 1.2, 0.5, self.sr)
            y, _ = _biquad_filter(y, pb, pa, np.zeros(2, dtype=np.float64))
            soul_rb = RubberBandStream(self.sr, finer_r3=False)
            soul_chunks = []
            for off in range(0, len(y), 480):
                blk = y[off : off + 480]
                if len(blk) < 480:
                    blk = np.pad(blk, (0, 480 - len(blk)))
                soul_chunks.append(soul_rb.process(blk, -0.35, formant_scale=0.88))
            soul_rb.close()
            soul = np.concatenate(soul_chunks)[: len(y)]
            y = (0.80 * y + 0.24 * soul).astype(np.float32)

        eff_tremor = min(0.65, slot.age_tremor + self._target_wound_tremor)
        if eff_tremor > 0.015:
            t_idx = np.arange(len(y), dtype=np.float32)
            y = (y * (1.0 + (0.16 * eff_tremor) * np.sin(2.0 * math.pi * 5.1 * t_idx / self.sr))).astype(np.float32)
        if slot.slot_id not in self.neural_slots:
            y, _ = _biquad_filter(y, self._soft_b, self._soft_a, np.zeros(2))
        return np.clip(y, -0.92, 0.92).astype(np.float32)

    def process_block(self, pcm_in: np.ndarray) -> np.ndarray:
        with self._dsp_lock:
            return self._process_block_locked(pcm_in)

    def _tame_piercing_highs(self, y: np.ndarray) -> np.ndarray:
        """Dynamic >2.5kHz de-esser & anti-howl resonance clamp: transparent on normal speech, clamps loud high-freq screech."""
        y, self._soft_zi = _biquad_filter(y, self._soft_b, self._soft_a, self._soft_zi)
        hi_band, self._deess_zi = _biquad_filter(y, self._deess_hp_b, self._deess_hp_a, self._deess_zi)
        hi_rms = float(np.sqrt(np.mean(hi_band * hi_band)) + 1e-8)
        full_rms = float(np.sqrt(np.mean(y * y)) + 1e-8)
        # Clamp both absolute >2.5kHz piercing energy (>0.052 RMS) and excessive high-to-total ratio at medium/high volume
        ceil_rms = min(0.052, max(0.018, 0.46 * full_rms))
        target_g = 1.0 if hi_rms <= ceil_rms else float(np.clip(ceil_rms / hi_rms, 0.16, 1.0))
        alpha = 0.70 if target_g < self._deess_gain else 0.15
        prev_g = self._deess_gain
        self._deess_gain = (1.0 - alpha) * prev_g + alpha * target_g
        if prev_g < 0.995 or self._deess_gain < 0.995:
            ramp = np.linspace(prev_g, self._deess_gain, len(y), dtype=np.float32)
            y = (y - (1.0 - ramp) * hi_band).astype(np.float32)
        y, self._air_lp_zi = _biquad_filter(y, self._air_lp_b, self._air_lp_a, self._air_lp_zi)
        return y

    def _process_block_locked(self, pcm_in: np.ndarray) -> np.ndarray:
        x_raw = np.asarray(pcm_in, dtype=np.float32)
        n = len(x_raw)
        self._step_wound_smoothing()
        # 1. Strip <70Hz mic breath-plosives / DC offset BEFORE RNNoise & preamp
        x_hp, self._dc_hp_zi = _biquad_filter(x_raw, self._dc_hp_b, self._dc_hp_a, self._dc_hp_zi)

        # 2. Detect strong harmonic vocal periodicity (protects sustained singing notes) & run RNNoise + Speech VAD gate
        hp_rms = float(np.sqrt(np.mean(x_hp * x_hp))) if n else 0.0
        self._update_speaker_f0(x_hp)
        periodic_voiced = bool(hp_rms >= 0.030 and self._pitch_gap == 0 and 75.0 <= self.speaker_f0_hz <= 440.0)
        x_denoised, speech_env, is_speaking = self.rnnoise_vad.process(
            x_hp,
            enabled=self.denoise_enabled,
            periodic_voiced=periodic_voiced,
        )

        # 3. Smooth loud-input auto-leveler prevents shouting / high notes from slamming into harsh tanh harmonics
        blk_pk = float(np.max(np.abs(x_denoised))) if n else 0.0
        atk = 0.68 if blk_pk > self._in_peak_env else 0.06
        prev_pk = self._in_peak_env
        self._in_peak_env = (1.0 - atk) * prev_pk + atk * max(blk_pk, 0.12)
        g_start = min(self.input_preamp, 0.68 / max(0.38, prev_pk))
        g_end = min(self.input_preamp, 0.68 / max(0.38, self._in_peak_env))
        g_ramp = np.linspace(g_start, g_end, n, dtype=np.float32) if abs(g_end - g_start) > 1e-3 else g_end
        x = (np.tanh(x_denoised * g_ramp * 1.12) * 0.88).astype(np.float32)
        clean_ooc = self._denoise_nearfield(x) if not self.denoise_enabled else x
        transients, _ = self.bbox.process(x)

        slot = self.active_slot
        laugh_active = self.laugh_mixer.is_laughing

        # Branch A: 【🔥 有情感】(`emotion_enabled` ON in IC mode) -> Full 8766 `acted_verbatim` (VAD -> ASR+声学情绪 -> 情绪/笑哭编译 -> TTS).
        # CRITICAL: Mute live mic-to-ear passthrough while recording/synthesizing so user NEVER hears raw/-8.5st voice before TTS!
        if self.crossfader.target_ic and (self.emotion_enabled or self.emotion_slider > 0):
            sts_audio, has_sts = self.sts_fifo.pop_into(n)
            self.last_block_has_event_audio = bool(has_sts or laugh_active)
            if not (self.suppress_vad_when_playing_speakers and self.last_block_has_event_audio):
                self._capture_emotion_vad(clean_ooc)
            ic_voice = sts_audio if has_sts else np.zeros(n, dtype=np.float32)
            ic_voice = self.laugh_mixer.mix(ic_voice)
            mixed = self.crossfader.mix(ic_voice, clean_ooc)
            return np.clip(mixed * self.output_gain, -0.88, 0.88).astype(np.float32)

        # Branch B: 【🎛️ 没情感】 + `custom_forged` (自捏声线) -> Always use authentic ElevenLabs Verbatim STS (NEVER fake -8.5st local DSP!).
        if self.crossfader.target_ic and slot.slot_id == "custom_forged":
            sts_audio, has_sts = self.sts_fifo.pop_into(n)
            self.last_block_has_event_audio = bool(has_sts or laugh_active)
            if slot.elevenlabs_voice_id:
                if not (self.suppress_vad_when_playing_speakers and self.last_block_has_event_audio):
                    self._capture_sts_vad(clean_ooc, slot.elevenlabs_voice_id)
                ic_voice = sts_audio if has_sts else np.zeros(n, dtype=np.float32)
            else:
                # No custom voice forged/mounted yet -> clean 0st original voice (never -8.5st!)
                ic_voice = sts_audio if has_sts else clean_ooc
            ic_voice = self.laugh_mixer.mix(ic_voice)
            mixed = self.crossfader.mix(ic_voice, clean_ooc)
            return np.clip(mixed * self.output_gain, -0.88, 0.88).astype(np.float32)

        # Branch C: 【🎛️ 没情感】 + Built-in / Neural RVC / Harmony Slots -> Real-time low-latency voice conversion & singing!
        sts_audio, has_sts = self.sts_fifo.pop_into(n)
        self.last_block_has_event_audio = bool(has_sts or laugh_active)

        rms_db = 20.0 * math.log10(float(np.sqrt(np.mean(clean_ooc * clean_ooc)) + 1e-6))
        base_dyn = float(np.clip((rms_db + 34.0) / 22.0, 0.0, 1.0))
        emotion_boost = min(1.0, base_dyn * 0.75)

        shift_st, formant = self._compute_adaptive_shift(slot, n)
        if slot.harmony_mix > 0.01:
            lead = self.pitch_shifter.process(clean_ooc, shift_st, formant_scale=formant)
            voiced = self.pop_harmony.process(lead, slot.harmony_mix)
        elif self._vc_fn is not None:
            # Feed RNNoise-cleaned & speech-gated `x` into neural RVC:
            # non-speech ambient noise is strictly 0.0 (eliminating RVC "胡言乱语" hallucinations),
            # while active speech retains crisp Chinese initials via RealtimeRnnoiseVad's dry-air blend.
            vc_in = (x if (is_speaking or speech_env > 0.0) else np.zeros(n, dtype=np.float32)) if slot.slot_id in self.neural_slots else clean_ooc
            voiced = self._vc_fn(vc_in, slot, emotion_boost, shift_st, formant)
        else:
            voiced = self.pitch_shifter.process(clean_ooc, shift_st, formant_scale=formant)

        ic_voice = self._apply_character_fx(voiced, slot, emotion_boost)
        if slot.transient_boost > 0.01 and slot.slot_id not in self.neural_slots:
            ic_voice = np.clip(ic_voice + transients * (0.30 * slot.transient_boost), -0.95, 0.95).astype(np.float32)
        if slot.slot_id not in self.neural_slots:
            ic_voice = self._match_laugh(ic_voice, slot.slot_id)
        # Preserve 100% of neural RVC .pth high-frequency timbre (e.g. Goblin 1.5-4kHz nasal bite) on headphones;
        # only engage anti-howl high-frequency clamp on DSP slots or open laptop speakers!
        if slot.slot_id not in self.neural_slots or self.suppress_vad_when_playing_speakers:
            ic_voice = self._tame_piercing_highs(ic_voice)

        if has_sts:
            ic_voice = sts_audio
        ic_voice = self.laugh_mixer.mix(ic_voice)

        mixed = self.crossfader.mix(ic_voice, clean_ooc)
        return np.clip(mixed * self.output_gain, -0.88, 0.88).astype(np.float32)
