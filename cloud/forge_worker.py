"""Scheme B Cloud GPU Forge Worker Specification & Packaging Contract.

Pipeline (target wall-clock: 45-60s on a warm-resident RTX 4090 / A100 container):
1. Input: 5-10s user dry voice recording + natural language timbre prompt.
2. Synthetic Multi-Pitch Singing & Speech Expansion (8-12s concurrent API/model calls):
   - Blends user vocal identity with natural-language prompt to synthesize ~50s of
     noise-free dry target audio covering:
     * 3 melodic vowel scales across 1.5 octaves (guarantees board-side singing stability)
     * 5 phonetically rich lines
     * 4 standalone paralinguistic clips (`chuckle.wav`, `belly_laugh.wav`, `sneer.wav`, `sigh.wav`)
3. Warm-Resident Fast Fine-Tune (25-35s):
   - Preloaded ContentVec + RMVPE + 32kHz iSTFT-NSF-RVC base checkpoint in GPU VRAM.
   - Fine-tunes decoder/projection layers for 50-60 epochs (`index_rate=0`, no 50MB FAISS index).
   - Exports quantized `.onnx` (~12-16MB) + `manifest.json` + 4 laugh `.wav` clips into `.vpack` tar.gz.
4. Edge Delivery (3-5s):
   - Khadas Edge2 downloads `.vpack` over phone 5G hotspot and hot-mounts into `custom_forged` slot.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List


@dataclass
class ForgedVoiceManifest:
    voice_id: str
    display_name: str
    prompt: str
    sample_rate: int = 32000
    recommended_f0_shift: int = 0
    onnx_filename: str = "generator_istft_fp16.onnx"
    laugh_files: Dict[str, str] = field(
        default_factory=lambda: {
            "chuckle": "laughs/chuckle.wav",
            "belly_laugh": "laughs/belly_laugh.wav",
            "sneer": "laughs/sneer.wav",
            "sigh": "laughs/sigh.wav",
        }
    )
    singing_phrases_included: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


SYNTHETIC_EXPANSION_SCRIPTS: List[str] = [
    # Spoken phonetic coverage (ZH + EN for CES visitors)
    "Listen closely, every shadow in this hall remembers the oath we swore tonight.",
    "Haha, pour another round! No storm out there is gonna stop this party!",
    "握紧你的武器，穿过这片风雪之后，就没有回头路了。",
    "别紧张，深呼吸，跟着节拍把高音稳稳地推上去。",
    # Melodic / sustained vowel phrases for singing F0 continuity
    "Laaa—ohhh—miii—sooo, holding the melody high above the clouds!",
    "Ahhh—eee—oooh, drifting softly down into the deep midnight sea.",
]
