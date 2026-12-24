"""ALSA audio device discovery & strict role pinning for Khadas Edge2.

Rules:
1. Capture (Mic): Prefer external USB dynamic microphone; fallback to onboard
   PDM mic array (`rockchipsoundmi` / `card 2`); NEVER select the inline mic
   of a USB-C headset when a dedicated mic is present.
2. Playback (Headphones): Prefer external USB-C headphones / USB DAC; never
   route monitor ear-return back into the microphone's own 3.5mm jack if a
   dedicated headphone device exists.
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from typing import List, Optional


@dataclass(frozen=True)
class AlsaDevice:
    card: int
    device: int
    card_id: str
    name: str
    direction: str  # "capture" | "playback"

    @property
    def hw_id(self) -> str:
        return f"plughw:{self.card},{self.device}"


_CARD_RE = re.compile(
    r"^card\s+(\d+):\s+([^\s\[]+)\s+\[([^\]]+)\],\s+device\s+(\d+):\s+(.+)$"
)

_HEADSET_KEYWORDS = ("headset", "headphone", "earphone", "earbud", "wh-1000", "airpods", "dac")
_MIC_KEYWORDS = ("mic", "samson", "q2u", "atr2100", "fifine", "maono", "shure", "mv7", "audio-technica")
_VIDEO_OUT_KEYWORDS = ("rockchipdp", "rockchiphdmi", "hdmi", "dp0")


def parse_alsa_list(output: str, direction: str) -> List[AlsaDevice]:
    devices: List[AlsaDevice] = []
    for raw_line in output.splitlines():
        m = _CARD_RE.match(raw_line.strip())
        if not m:
            continue
        devices.append(
            AlsaDevice(
                card=int(m.group(1)),
                card_id=m.group(2).strip(),
                name=f"{m.group(3).strip()} ({m.group(5).strip()})",
                device=int(m.group(4)),
                direction=direction,
            )
        )
    return devices


def list_alsa_devices() -> tuple[List[AlsaDevice], List[AlsaDevice]]:
    cap_out = subprocess.run(["arecord", "-l"], capture_output=True, text=True, check=False).stdout
    play_out = subprocess.run(["aplay", "-l"], capture_output=True, text=True, check=False).stdout
    return parse_alsa_list(cap_out, "capture"), parse_alsa_list(play_out, "playback")


def select_io_pair(
    captures: List[AlsaDevice],
    playbacks: List[AlsaDevice],
) -> tuple[Optional[AlsaDevice], Optional[AlsaDevice]]:
    """Pin input mic and output USB-C headphones without cross-selecting headset mic."""
    chosen_out: Optional[AlsaDevice] = None
    # 1. Pick USB-C headphones / USB DAC first (non-HDMI/DP)
    usb_outs = [
        d for d in playbacks
        if not any(k in d.card_id.lower() or k in d.name.lower() for k in _VIDEO_OUT_KEYWORDS)
    ]
    if usb_outs:
        # Prefer explicit headphone/DAC names over dual-direction USB mics
        usb_outs.sort(
            key=lambda d: (
                any(k in d.name.lower() or k in d.card_id.lower() for k in _HEADSET_KEYWORDS),
                -d.card,
            ),
            reverse=True,
        )
        chosen_out = usb_outs[0]
    elif playbacks:
        chosen_out = playbacks[0]

    # 2. Pick external USB mic (excluding the chosen USB-C headphone card if another mic exists!)
    chosen_in: Optional[AlsaDevice] = None
    onboard_mics = [d for d in captures if "rockchipsoundmi" in d.card_id.lower() or "pdm" in d.name.lower()]
    ext_mics = [d for d in captures if d not in onboard_mics]

    dedicated_mics = [
        d for d in ext_mics
        if chosen_out is None or d.card != chosen_out.card
    ]
    if dedicated_mics:
        dedicated_mics.sort(
            key=lambda d: any(k in d.name.lower() or k in d.card_id.lower() for k in _MIC_KEYWORDS),
            reverse=True,
        )
        chosen_in = dedicated_mics[0]
    elif onboard_mics:
        chosen_in = onboard_mics[0]
    elif ext_mics:
        chosen_in = ext_mics[0]

    return chosen_in, chosen_out


if __name__ == "__main__":
    caps, plays = list_alsa_devices()
    mic, hp = select_io_pair(caps, plays)
    print("Capture devices:", caps)
    print("Playback devices:", plays)
    print(f"Pinned Input  -> {mic.hw_id if mic else 'NONE'} ({mic.name if mic else ''})")
    print(f"Pinned Output -> {hp.hw_id if hp else 'NONE'} ({hp.name if hp else ''})")
