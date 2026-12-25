"""macOS CoreAudio full-duplex engine, device state machine & BlackHole virtual-mic router.

Drop-in `darwin` counterpart to `edge/alsa_duplex.py` + `edge/audio_devices.py`.
Keeps the exact same `start()` / `stop()` / `process_cb(mono_48k)` / telemetry contract
as `AlsaDuplexRunner`, while solving macOS-specific audio pitfalls:
1. Dedicated Mic Pinning: Prefers USB dynamic mics (Shure MV7+, Q2U, Fifine, etc.),
   never accidentally selects `BlackHole` as input (feedback loop) or Bluetooth
   headset mic (which forces AirPods into muffled 16kHz HFP mode).
2. Independent Dual Output:
   - Headphone Monitor output scaled by `monitor_gain` (0..100% software gain, NEVER
     touching macOS system volume) with click-free mute toggle.
   - `BlackHole 2ch` Virtual Mic output driven at full unity level (`virtual_mic_gain`)
     so WeChat / Discord / games receive loud, clean converted audio regardless of
     headphone listening volume.
3. Self-Healing Watchdog: Detects USB/Bluetooth hot-plug or macOS system-input hijack
   and recovers streams cleanly without PortAudio dual-stream crashes.
"""

from __future__ import annotations

import math
import shutil
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

try:
    import sounddevice as sd
except Exception:  # pragma: no cover - headless Linux fallback
    sd = None  # type: ignore[assignment]


_DEDICATED_MIC_KEYWORDS = (
    "shure",
    "mv7",
    "mv88",
    "samson",
    "q2u",
    "atr2100",
    "fifine",
    "maono",
    "audio-technica",
    "rode",
    "blue yeti",
    "hyperx",
    "elgato",
    "usb mic",
)
_HEADSET_KEYWORDS = ("airpods", "headphone", "headset", "earphone", "beats", "wh-1000", "bose", "usb-c", "耳机")
_BLUETOOTH_HEADSET_KEYWORDS = ("airpods", "beats", "wh-1000", "wf-1000", "bose", "buds", "freebuds", "耳夹")
_VIRTUAL_KEYWORDS = ("blackhole", "loopback", "vb-cable", "soundflower")
_PHONE_MIC_KEYWORDS = ("iphone", "huawei", "mate", "continuity")


@dataclass(frozen=True)
class MacAudioDevice:
    index: int
    name: str
    max_in: int
    max_out: int
    default_sr: float
    is_default_in: bool = False
    is_default_out: bool = False

    @property
    def is_virtual(self) -> bool:
        low = self.name.lower()
        return any(k in low for k in _VIRTUAL_KEYWORDS)

    @property
    def is_dedicated_mic(self) -> bool:
        low = self.name.lower()
        return self.max_in > 0 and any(k in low for k in _DEDICATED_MIC_KEYWORDS)

    @property
    def is_headset(self) -> bool:
        low = self.name.lower()
        return any(k in low for k in _HEADSET_KEYWORDS)

    @property
    def is_phone_mic(self) -> bool:
        low = self.name.lower()
        return self.max_in > 0 and any(k in low for k in _PHONE_MIC_KEYWORDS)

    @property
    def is_builtin_mic(self) -> bool:
        low = self.name.lower()
        return self.max_in > 0 and ("macbook" in low or "built-in" in low or "内置" in low or "麦克风" in low) and not self.is_headset and not self.is_phone_mic

    @property
    def is_builtin_speaker(self) -> bool:
        low = self.name.lower()
        return self.max_out > 0 and ("扬声器" in low or "speakers" in low)


def reinit_portaudio_devices() -> None:
    """Force PortAudio to re-enumerate CoreAudio devices (required on macOS after Bluetooth/USB reconnect)."""
    if sd is None:
        return
    try:
        sd._terminate()
    except Exception:
        pass
    try:
        sd._initialize()
    except Exception:
        pass


def reconnect_paired_phone_bluetooth() -> List[str]:
    """Attempt Bluetooth reconnect for paired phones (e.g. HUAWEI Mate XT / iPhone) via `blueutil` if disconnected."""
    bu = shutil.which("blueutil") or ("/opt/homebrew/bin/blueutil" if shutil.which("/opt/homebrew/bin/blueutil") else "")
    if not bu:
        return []
    reconnected: List[str] = []
    try:
        out = subprocess.run([bu, "--paired"], capture_output=True, text=True, timeout=3.0).stdout
        seen_addrs: set[str] = set()
        for line in out.splitlines():
            low = line.lower()
            if not any(k in low for k in ("mate", "huawei", "iphone", "pixel", "phone")) or "watch" in low:
                continue
            if "address:" not in low:
                continue
            addr = line.split("address:", 1)[1].split(",", 1)[0].strip()
            if not addr or addr in seen_addrs:
                continue
            seen_addrs.add(addr)
            if "not connected" in low:
                subprocess.run([bu, "--connect", addr], capture_output=True, text=True, timeout=4.5)
            reconnected.append(addr)
    except Exception:
        pass
    return reconnected


def list_mac_devices(force_reinit: bool = False) -> Tuple[List[MacAudioDevice], List[MacAudioDevice]]:
    """Return `(inputs, outputs)` from CoreAudio via sounddevice."""
    if sd is None:
        return [], []
    if force_reinit:
        reinit_portaudio_devices()
    raw_devs = sd.query_devices()
    try:
        def_in, def_out = sd.default.device
    except Exception:
        def_in, def_out = -1, -1

    inputs: List[MacAudioDevice] = []
    outputs: List[MacAudioDevice] = []
    for idx, d in enumerate(raw_devs):
        max_in = int(d.get("max_input_channels", 0))
        max_out = int(d.get("max_output_channels", 0))
        item = MacAudioDevice(
            index=idx,
            name=str(d.get("name", f"Device {idx}")),
            max_in=max_in,
            max_out=max_out,
            default_sr=float(d.get("default_samplerate", 48000.0)),
            is_default_in=(idx == def_in),
            is_default_out=(idx == def_out),
        )
        if max_in > 0:
            inputs.append(item)
        if max_out > 0:
            outputs.append(item)
    return inputs, outputs


def select_mac_io(
    inputs: List[MacAudioDevice],
    outputs: List[MacAudioDevice],
    mic_source: str = "auto",
    preferred_in: Optional[str] = None,
    preferred_out: Optional[str] = None,
) -> Tuple[Optional[MacAudioDevice], Optional[MacAudioDevice], Optional[MacAudioDevice]]:
    """Select `(input_mic, monitor_output, virtual_mic_output)` safely on macOS."""
    virtual_out = next((o for o in outputs if "blackhole" in o.name.lower()), None)
    if virtual_out is None:
        virtual_out = next((o for o in outputs if o.is_virtual), None)

    # 1. Monitor Output selection (never pick BlackHole as ear monitor)
    real_outs = [o for o in outputs if not o.is_virtual]
    chosen_mon: Optional[MacAudioDevice] = None
    if preferred_out:
        chosen_mon = next(
            (o for o in real_outs if str(o.index) == str(preferred_out) or preferred_out.lower() in o.name.lower()),
            None,
        )
    if chosen_mon is None:
        # Prefer system default output if it's a real speaker/headphone (e.g. AirPods Pro or MacBook speakers),
        # avoiding dual-direction USB mic 3.5mm jack unless user explicitly picked it or it's system default.
        default_real = next((o for o in real_outs if o.is_default_out), None)
        if default_real is not None and not default_real.is_dedicated_mic:
            chosen_mon = default_real
        else:
            headsets = [o for o in real_outs if o.is_headset]
            speakers = [o for o in real_outs if o.is_builtin_speaker]
            chosen_mon = (headsets[0] if headsets else (speakers[0] if speakers else (real_outs[0] if real_outs else None)))

    # 2. Input Mic selection (NEVER pick virtual loopback as input!)
    real_ins = [i for i in inputs if not i.is_virtual]
    chosen_in: Optional[MacAudioDevice] = None
    if preferred_in and preferred_in != "auto":
        chosen_in = next(
            (i for i in real_ins if str(i.index) == str(preferred_in) or preferred_in.lower() in i.name.lower()),
            None,
        )

    if chosen_in is None:
        if mic_source == "headset":
            chosen_in = next((i for i in real_ins if i.is_headset), None)
        if chosen_in is None:
            # Priority: Dedicated USB dynamic mic (Shure MV7+) > Built-in Mac mic > Phone mic > Headset mic
            dedicated = [i for i in real_ins if i.is_dedicated_mic]
            builtin = [i for i in real_ins if i.is_builtin_mic]
            non_headset = [i for i in real_ins if not i.is_headset]
            if dedicated:
                chosen_in = dedicated[0]
            elif builtin:
                chosen_in = builtin[0]
            elif non_headset:
                chosen_in = non_headset[0]
            elif real_ins:
                chosen_in = real_ins[0]

    return chosen_in, chosen_mon, virtual_out


def ensure_blackhole_unity_volume() -> None:
    """Ensure macOS hasn't left BlackHole 2ch internal volume attenuated at 44%, without touching user speaker volume."""
    sw = shutil.which("SwitchAudioSource")
    if not sw:
        return
    try:
        cur_in = subprocess.run([sw, "-t", "input", "-c"], capture_output=True, text=True, timeout=2.0).stdout.strip()
        if "blackhole" in cur_in.lower():
            subprocess.run(["osascript", "-e", "set volume input volume 100"], capture_output=True, timeout=2.0)
    except Exception:
        pass


def _switch_audio_bin() -> str:
    return shutil.which("SwitchAudioSource") or ("/opt/homebrew/bin/SwitchAudioSource" if shutil.which("/opt/homebrew/bin/SwitchAudioSource") else "")


def get_macos_default_input_name() -> str:
    sw = _switch_audio_bin()
    if not sw:
        return ""
    try:
        return subprocess.run([sw, "-t", "input", "-c"], capture_output=True, text=True, timeout=2.0).stdout.strip()
    except Exception:
        return ""


def get_macos_default_output_name() -> str:
    sw = _switch_audio_bin()
    if not sw:
        return ""
    try:
        return subprocess.run([sw, "-t", "output", "-c"], capture_output=True, text=True, timeout=2.0).stdout.strip()
    except Exception:
        return ""


def list_macos_output_names() -> Tuple[str, ...]:
    """Read live macOS output device names without touching PortAudio (safe for hotplug polling)."""
    sw = _switch_audio_bin()
    if not sw:
        return ()
    try:
        out = subprocess.run([sw, "-a", "-t", "output"], capture_output=True, text=True, timeout=2.0).stdout
        return tuple(sorted(line.strip() for line in out.splitlines() if line.strip()))
    except Exception:
        return ()


def list_macos_input_names() -> Tuple[str, ...]:
    """Read live macOS input device names without touching PortAudio (safe for hotplug polling)."""
    sw = _switch_audio_bin()
    if not sw:
        return ()
    try:
        out = subprocess.run([sw, "-a", "-t", "input"], capture_output=True, text=True, timeout=2.0).stdout
        return tuple(sorted(line.strip() for line in out.splitlines() if line.strip()))
    except Exception:
        return ()


def set_macos_default_input(device_name: str) -> bool:
    sw = _switch_audio_bin()
    if not sw or not device_name:
        return False
    try:
        rc = subprocess.run([sw, "-t", "input", "-s", device_name], capture_output=True, text=True, timeout=2.5).returncode
        if rc == 0 and "blackhole" in device_name.lower():
            subprocess.run(["osascript", "-e", "set volume input volume 100"], capture_output=True, timeout=2.0)
        return rc == 0
    except Exception:
        return False


def is_bluetooth_headset_name(name: str) -> bool:
    low = (name or "").lower()
    return any(k in low for k in _BLUETOOTH_HEADSET_KEYWORDS)


def release_bluetooth_hfp_input(inputs: List[MacAudioDevice], current_sys_in: str = "") -> str:
    """If macOS system Default Input is a Bluetooth headset (e.g. AirPods Pro @ 24kHz HFP),
    automatically switch system Default Input to the built-in Mac mic or USB dedicated mic.

    Keeping macOS Default Input off Bluetooth headsets prevents CoreAudio from activating
    narrowband HFP/SCO telephony mode, keeping AirPods/XM6 in full 48kHz A2DP stereo and
    avoiding ~80% `coreaudiod` resampling CPU spikes.
    """
    cur = current_sys_in or get_macos_default_input_name()
    if not cur or "blackhole" in cur.lower() or not is_bluetooth_headset_name(cur):
        return ""
    # Prefer built-in Mac mic first (zero external wireless handshake), then dedicated USB mic
    candidates = [d for d in inputs if d.is_builtin_mic and not d.is_virtual]
    if not candidates:
        candidates = [d for d in inputs if d.is_dedicated_mic and not d.is_virtual]
    if not candidates:
        candidates = [d for d in inputs if not d.is_virtual and not d.is_headset and not is_bluetooth_headset_name(d.name)]
    if not candidates:
        return ""
    target_name = candidates[0].name
    if set_macos_default_input(target_name):
        return target_name
    return ""


class CoreAudioDuplexRunner:
    """macOS CoreAudio 48kHz/10ms runner with dual output (Monitor + BlackHole 2ch) and hot-plug resilience."""

    def __init__(
        self,
        input_index: int,
        monitor_index: Optional[int],
        virtual_index: Optional[int],
        process_cb: Callable[[np.ndarray], np.ndarray],
        sample_rate: int = 48000,
        block_frames: int = 480,  # 10 ms @ 48 kHz
        monitor_enabled: bool = True,
        virtual_enabled: bool = True,
        monitor_volume_pct: int = 55,
        virtual_gain: float = 1.65,
        speaker_anti_howl: bool = False,
        is_event_playback_fn: Optional[Callable[[], bool]] = None,
    ) -> None:
        self.input_index = input_index
        self.monitor_index = monitor_index
        self.virtual_index = virtual_index
        self.process_cb = process_cb
        self.sample_rate = sample_rate
        self.block_frames = block_frames
        self.monitor_enabled = monitor_enabled
        self.virtual_enabled = virtual_enabled
        self.monitor_volume_pct = max(0, min(100, int(monitor_volume_pct)))
        self.virtual_gain = float(virtual_gain)
        self.speaker_anti_howl = bool(speaker_anti_howl)
        self.is_event_playback_fn = is_event_playback_fn

        self._in_stream: Any = None
        self._mon_stream: Any = None
        self._virt_stream: Any = None

        self._prebuffer_blocks = 3  # 30ms jitter cushion eliminates dual-clock callback dropouts
        self._max_fifo_blocks = 8   # 80ms cap prevents latency drift on wireless mics
        self._mon_fifo: deque[Tuple[np.ndarray, bool]] = deque(maxlen=16)
        self._virt_fifo: deque[np.ndarray] = deque(maxlen=16)
        self._mon_primed = False
        self._virt_primed = False
        self._mon_prev_last = 0.0
        self._virt_prev_last = 0.0
        self._fifo_lock = threading.Lock()

        self.running = False
        self.last_error = ""
        self.in_peak_db = -100.0
        self.out_peak_db = -100.0
        self.loop_ms = 0.0
        self.underruns = 0

    def set_monitor_volume(self, vol_pct: int) -> None:
        self.monitor_volume_pct = max(0, min(100, int(vol_pct)))

    def start(self) -> None:
        if sd is None:
            self.last_error = "sounddevice 未安装"
            return
        self.stop()
        self.last_error = ""

        def _in_cb(indata: np.ndarray, frames: int, _time_info: Any, _status: Any) -> None:
            t0 = time.perf_counter()
            mono_in = np.asarray(indata[:, 0], dtype=np.float32)
            in_pk = float(np.max(np.abs(mono_in)) + 1e-7)
            self.in_peak_db = round(20.0 * math.log10(in_pk), 1)

            try:
                mono_out = self.process_cb(mono_in)
            except Exception as exc:
                self.last_error = f"DSP callback error: {exc}"
                mono_out = np.zeros(frames, dtype=np.float32)

            out_pk = float(np.max(np.abs(mono_out)) + 1e-7)
            self.out_peak_db = round(20.0 * math.log10(out_pk), 1)

            is_evt = bool(self.is_event_playback_fn()) if self.is_event_playback_fn is not None else False
            with self._fifo_lock:
                if self._mon_stream is not None:
                    if len(self._mon_fifo) >= self._max_fifo_blocks:
                        self._mon_fifo.popleft()
                    self._mon_fifo.append((mono_out.copy(), is_evt))
                    if len(self._mon_fifo) >= self._prebuffer_blocks:
                        self._mon_primed = True
                if self._virt_stream is not None:
                    if len(self._virt_fifo) >= self._max_fifo_blocks:
                        self._virt_fifo.popleft()
                    self._virt_fifo.append(mono_out.copy())
                    if len(self._virt_fifo) >= self._prebuffer_blocks:
                        self._virt_primed = True

            self.loop_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        def _smooth_edge(samples: np.ndarray, prev_val: float) -> np.ndarray:
            """Apply 1.5ms ramp only when recovering from an underrun/drop to eliminate step clicks."""
            if len(samples) >= 72 and abs(float(samples[0]) - prev_val) > 0.06:
                ramp = np.linspace(0.0, 1.0, 72, dtype=np.float32)
                samples = samples.copy()
                samples[:72] = prev_val * (1.0 - ramp) + samples[:72] * ramp
            return samples

        def _fade_to_zero(out_buf: np.ndarray, prev_val: float) -> float:
            out_buf.fill(0.0)
            if abs(prev_val) > 1e-4:
                n_fade = min(len(out_buf), 72)
                decay = prev_val * np.linspace(1.0, 0.0, n_fade, dtype=np.float32)
                out_buf[:n_fade, 0] = decay
                if out_buf.shape[1] > 1:
                    out_buf[:n_fade, 1] = decay
            return 0.0

        def _mon_cb(outdata: np.ndarray, frames: int, _time_info: Any, _status: Any) -> None:
            if not self.monitor_enabled or self.monitor_volume_pct <= 0:
                self._mon_prev_last = _fade_to_zero(outdata, self._mon_prev_last)
                return
            item: Optional[Tuple[np.ndarray, bool]] = None
            with self._fifo_lock:
                if self._mon_primed and self._mon_fifo:
                    item = self._mon_fifo.popleft()
                    if not self._mon_fifo:
                        self._mon_primed = False
            if item is None:
                self.underruns += 1
                self._mon_prev_last = _fade_to_zero(outdata, self._mon_prev_last)
                return
            chunk, is_evt = item
            if self.speaker_anti_howl and not is_evt:
                self._mon_prev_last = _fade_to_zero(outdata, self._mon_prev_last)
                return
            gain = (self.monitor_volume_pct / 100.0) ** 1.35
            scaled = np.clip(chunk[:frames] * gain, -0.92, 0.92).astype(np.float32)
            scaled = _smooth_edge(scaled, self._mon_prev_last)
            self._mon_prev_last = float(scaled[-1]) if len(scaled) else 0.0
            outdata[:, 0] = scaled
            if outdata.shape[1] > 1:
                outdata[:, 1] = scaled

        def _virt_cb(outdata: np.ndarray, frames: int, _time_info: Any, _status: Any) -> None:
            if not self.virtual_enabled:
                self._virt_prev_last = _fade_to_zero(outdata, self._virt_prev_last)
                return
            chunk: Optional[np.ndarray] = None
            with self._fifo_lock:
                if self._virt_primed and self._virt_fifo:
                    chunk = self._virt_fifo.popleft()
                    if not self._virt_fifo:
                        self._virt_primed = False
            if chunk is None:
                self._virt_prev_last = _fade_to_zero(outdata, self._virt_prev_last)
                return
            boosted = (np.tanh(chunk[:frames] * self.virtual_gain) * 0.92).astype(np.float32)
            boosted = _smooth_edge(boosted, self._virt_prev_last)
            self._virt_prev_last = float(boosted[-1]) if len(boosted) else 0.0
            outdata[:, 0] = boosted
            if outdata.shape[1] > 1:
                outdata[:, 1] = boosted

        try:
            in_info = sd.query_devices(self.input_index)
            in_ch = max(1, min(2, int(in_info.get("max_input_channels", 1))))
            self._in_stream = sd.InputStream(
                device=self.input_index,
                samplerate=self.sample_rate,
                blocksize=self.block_frames,
                channels=in_ch,
                dtype="float32",
                latency="low",
                callback=_in_cb,
            )

            if self.virtual_index is not None and self.virtual_enabled:
                v_info = sd.query_devices(self.virtual_index)
                v_ch = max(1, min(2, int(v_info.get("max_output_channels", 2))))
                self._virt_stream = sd.OutputStream(
                    device=self.virtual_index,
                    samplerate=self.sample_rate,
                    blocksize=self.block_frames,
                    channels=v_ch,
                    dtype="float32",
                    latency="low",
                    callback=_virt_cb,
                )

            if (
                self.monitor_index is not None
                and self.monitor_enabled
                and self.monitor_index != self.virtual_index
            ):
                try:
                    m_info = sd.query_devices(self.monitor_index)
                    m_ch = max(1, min(2, int(m_info.get("max_output_channels", 2))))
                    self._mon_stream = sd.OutputStream(
                        device=self.monitor_index,
                        samplerate=self.sample_rate,
                        blocksize=self.block_frames,
                        channels=m_ch,
                        dtype="float32",
                        latency="low",
                        callback=_mon_cb,
                    )
                except Exception as mon_exc:
                    # Keep primary virtual mic running even if Bluetooth headset transiently drops
                    self.last_error = f"监听耳机暂不可用（虚拟麦正常）: {mon_exc}"
                    self._mon_stream = None

            # 1. Start input stream first with brief fill before opening outputs.
            self._in_stream.start()
            time.sleep(0.025)
            if self._virt_stream is not None:
                self._virt_stream.start()
            if self._mon_stream is not None:
                self._mon_stream.start()
            self.running = bool(
                self._in_stream.active
                and (self._mon_stream is None or self._mon_stream.active)
                and (self._virt_stream is None or self._virt_stream.active)
            )
            if self._mon_stream is not None and not self._mon_stream.active:
                self.last_error = "监听输出流未激活，正在重试连接耳机"
            ensure_blackhole_unity_volume()
        except Exception as exc:
            self.last_error = str(exc)
            self.stop()
            self.last_error = str(exc)

    def stop(self) -> None:
        self.running = False
        for attr in ("_in_stream", "_mon_stream", "_virt_stream"):
            st = getattr(self, attr, None)
            setattr(self, attr, None)
            if st is not None:
                try:
                    st.stop()
                except Exception:
                    pass
                try:
                    st.close()
                except Exception:
                    pass
        with self._fifo_lock:
            self._mon_fifo.clear()
            self._virt_fifo.clear()
            self._mon_primed = False
            self._virt_primed = False
            self._mon_prev_last = 0.0
            self._virt_prev_last = 0.0
