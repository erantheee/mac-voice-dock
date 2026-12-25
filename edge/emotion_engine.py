"""0%-100% Emotion Intensity Engine, Silero VAD Gate & Deadpan Keyword Emotion Compiler.

Designed for 100% cross-platform parity across macOS and Khadas Edge2:
1. Hardware-offloaded continuous denoise assumption: uses lightweight local `silero_vad.onnx`
   only to gate phrase boundaries and block desk clicks/silence (never chewing up sibilants).
2. Deadpan Keyword Compiler ("哈哈哈", "呜呜呜", "嘤嘤嘤", "呵呵", "唉", etc.):
   - Pure keyword readings -> authentic tiered vocalizations (restrained chuckle/sniffle ->
     expressive laugh/sob -> breakdown belly-laugh / manic low-SAN laugh / choking cry)
     timbre-locked to the active character slot.
   - Mixed keyword + dialogue ("呜呜呜你别过来", "哈哈哈这也太离谱了") -> compiles literal
     onomatopoeia into paralinguistic breath/laugh/sob cues + lead-in vocalization while
     preserving dialogue words, numbers, and proper nouns 100% verbatim.
3. Timbre Consistency Lock: passes acted 48kHz output through the active character's
   neural RVC `.onnx`/`.rknn` model (or ElevenLabs custom voice / slot acoustic FX) so
   `0%` real-time and `100%` acted speech belong to the exact same character.
"""

from __future__ import annotations

import base64
import json
import math
import os
import re
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from cloud.elevenlabs_client import float32_to_wav_bytes

_REPO_ROOT = Path(__file__).resolve().parent.parent
_ENV_CANDIDATES = (
    _REPO_ROOT / ".env",
    _REPO_ROOT.parent / "rp-voice-proxy" / ".env",
)

VALID_EMOTIONS = {"happy", "sad", "angry", "fearful", "disgusted", "surprised", "calm"}

# Slot -> native Mandarin MiniMax base voice aligned with slot gender & register
SLOT_MINIMAX_VOICE: Dict[str, Tuple[str, int]] = {
    "girl_young": ("qiaopi_mengmei", 0),
    "woman_middle": ("Chinese (Mandarin)_Mature_Woman", -1),
    "woman_elder": ("Chinese (Mandarin)_Kind-hearted_Elder", -1),
    "man_young": ("clever_boy", -1),
    "man_middle": ("lengdan_xiongzhang", 0),
    "man_elder": ("Chinese (Mandarin)_Humorous_Elder", -1),
    "husband_custom": ("male-qn-jingying", 0),
    "frost_deathlord": ("audiobook_male_2", -2),
    "goblin": ("Chinese (Mandarin)_Unrestrained_Young_Man", 2),
    "pop_harmony": ("female-shaonv", 0),
    "custom_forged": ("male-qn-jingying", 0),
}

# Universal human vocalization / deadpan keyword patterns
_LAUGH_RE = re.compile(
    r"(?:哈{2,}|呵{2,}|嘿{2,}|嘻{2,}|噗哈+|噗嗤|笑死|桀{2,}|hahaha+|hehehe+|haha+)",
    re.IGNORECASE,
)
_CRY_RE = re.compile(
    r"(?:呜{2,}|呜啊+|哇哇大哭|抽泣|啜泣|哭死|好惨呜+|wuwuwu+)",
    re.IGNORECASE,
)
_WHIMPER_RE = re.compile(
    r"(?:嘤{2,}|嘤呜+|吸鼻子|QAQ|TAT|T_T|yingying+)",
    re.IGNORECASE,
)
_GASP_SIGH_RE = re.compile(
    r"(?:唉+|叹气|嘶——+|嘶~+|啊——+)",
    re.IGNORECASE,
)
_STRIP_PUNCT_RE = re.compile(r"[\s，。！？、…,.!?;:：；—\-~～\"'“”‘’()（）]+")


def load_api_key(name: str) -> str:
    """Load API key from environment, local `.env`, or sibling `rp-voice-proxy/.env`."""
    val = os.getenv(name, "").strip()
    if val:
        return val
    for env_p in _ENV_CANDIDATES:
        if env_p.exists():
            try:
                for line in env_p.read_text(encoding="utf-8").splitlines():
                    s = line.strip()
                    if not s or s.startswith("#"):
                        continue
                    if s.startswith(f"{name}="):
                        v = s.split("=", 1)[1].strip().strip('"').strip("'")
                        if v:
                            return v
            except Exception:
                continue
    return ""


class SileroVadGate:
    """Lightweight (<3ms) local Silero VAD v5 ONNX speech gate at 16kHz."""

    def __init__(self, model_path: Optional[str] = None) -> None:
        self._path = Path(model_path) if model_path else (_REPO_ROOT / "models" / "silero_vad.onnx")
        self._lock = threading.Lock()
        self._sess: Any = None
        self._failed = False

    def _get_sess(self) -> Any:
        if self._sess is not None or self._failed:
            return self._sess
        with self._lock:
            if self._sess is not None or self._failed:
                return self._sess
            if not self._path.exists():
                self._failed = True
                return None
            try:
                import onnxruntime as ort

                so = ort.SessionOptions()
                so.intra_op_num_threads = 1
                so.inter_op_num_threads = 1
                so.log_severity_level = 3
                self._sess = ort.InferenceSession(str(self._path), sess_options=so, providers=["CPUExecutionProvider"])
            except Exception:
                self._failed = True
                self._sess = None
            return self._sess

    def analyze_16k(
        self,
        pcm_16k: np.ndarray,
        threshold: float = 0.30,
        min_voiced_ms: int = 64,
    ) -> Tuple[bool, float, int]:
        """Return `(has_speech, max_prob, voiced_ms)` on 16kHz float32 mono PCM."""
        if len(pcm_16k) < 512:
            return False, 0.0, 0
        rms = float(np.sqrt(np.mean(pcm_16k * pcm_16k)))
        if rms < 0.0012:
            return False, 0.0, 0

        sess = self._get_sess()
        if sess is None:
            # Energy fallback if ONNX absent
            voiced_ms = int(len(pcm_16k) / 16) if rms >= 0.006 else 0
            return voiced_ms >= min_voiced_ms, (0.8 if voiced_ms else 0.0), voiced_ms

        try:
            state = np.zeros((2, 1, 128), dtype=np.float32)
            sr = np.array(16000, dtype=np.int64)
            context = np.zeros((1, 64), dtype=np.float32)
            chunk = 512  # 32ms @ 16kHz
            max_p = 0.0
            voiced = 0
            n_chunks = len(pcm_16k) // chunk
            for i in range(n_chunks):
                seg = pcm_16k[i * chunk : (i + 1) * chunk].astype(np.float32).reshape(1, chunk)
                inp = np.concatenate([context, seg], axis=1)
                with self._lock:
                    out, state = sess.run(None, {"input": inp, "state": state, "sr": sr})
                p = float(out[0][0])
                context = seg[:, -64:]
                if p > max_p:
                    max_p = p
                if p >= threshold:
                    voiced += 1
            voiced_ms = voiced * 32
            ok = (voiced_ms >= min_voiced_ms) or (max_p >= 0.62 and voiced_ms >= 32)
            return ok, round(max_p, 3), voiced_ms
        except Exception:
            return True, 0.75, min_voiced_ms


@dataclass
class EmotionalPlan:
    raw_text: str
    spoken_text: str
    keyword_kind: str        # "" | "laugh" | "cry" | "whimper" | "gasp"
    is_pure_keyword: bool    # True when utterance is purely "哈哈哈" / "呜呜呜" / "嘤嘤嘤"
    tier: int                # 1 (1-35%), 2 (36-74%), 3 (75-100%)
    effective_slider: int    # 1..100 after session wound/SAN floor
    emotion: str             # MiniMax emotion: happy | sad | angry | fearful | surprised | disgusted | calm
    vol: float               # 0.65..1.45
    speed: float             # 0.82..1.20
    pitch_delta: int         # -2..+2
    lead_in_clip_kind: str   # "" | "laugh" | "cry" | "whimper" (blended before mixed utterances)


def compute_pcm_intensity_16k(pcm_16k: np.ndarray) -> float:
    """Exact 8766 (`rp-voice-proxy`) 50ms windowed RMS peak & dynamic variance intensity [0.0..1.0]."""
    n = len(pcm_16k)
    if n < 800:
        return 0.0
    win = 800  # 50ms @ 16kHz
    n_wins = n // win
    frames = pcm_16k[: n_wins * win].reshape(n_wins, win)
    rms_vals = np.sqrt(np.mean(frames * frames, axis=1))
    peak = float(np.max(rms_vals))
    avg = float(np.mean(rms_vals))
    return float(np.clip(peak * 3.8 + (peak - avg) * 4.5, 0.0, 1.0))


def infer_dialogue_emotion(
    text: str,
    asr_emotion: str = "",
    acoustic_intensity: float = 0.0,
    session_hint: str = "calm",
    slider_pct: int = 50,
) -> str:
    """Exact 8766 (`rp-voice-proxy` `acted_verbatim`) semantic + ASR vocal emotion + acoustic intensity resolver."""
    t = (text or "").strip()
    raw = (asr_emotion or "").lower().strip()
    amp = float(acoustic_intensity or 0.0)

    # 1. Strong lexical / contextual cues in what the player actually said
    if any(w in t for w in ("滚", "妈的", "混蛋", "该死", "闭嘴", "找死", "放屁", "别惹", "去死", "凭什么", "胡说")):
        return "angry"
    if any(w in t for w in ("救命", "害怕", "别过来", "后面有", "不对劲", "快跑", "怪物", "发抖", "死定了", "完了", "有鬼")):
        return "fearful"
    if any(w in t for w in ("？！", "?!", "怎么可能", "卧槽", "真的假的", "天哪", "竟然", "什么鬼")):
        return "surprised"
    if any(w in t for w in ("哈哈", "嘿嘿", "太好了", "搞定", "漂亮", "开心", "成功了", "太棒了")):
        return "happy"
    if any(w in t for w in ("恶心", "真脏", "吐了", "晦气", "下流")):
        return "disgusted"
    if any(w in t for w in ("对不起", "唉", "难过", "可惜", "救不了", "撑不住", "永别", "呜", "嘤", "好痛", "好疼")):
        return "sad"

    # 2. Punctuation + vocal loudness burst cues
    if ("！" in t or "!" in t) and amp >= 0.48:
        return "surprised" if ("？" in t or "?" in t) else "angry"

    # 3. Debias Qwen3-ASR's tendency to label normal calm low-pitched speech as 'sad'
    mapped = {"fear": "fearful", "surprise": "surprised"}.get(raw, raw)
    if mapped == "sad" and amp < 0.30:
        mapped = "calm"
    if mapped in VALID_EMOTIONS and mapped != "calm":
        return mapped

    # 4. Loud/intense vocal delivery without explicit emotion label -> urgent/angry or surprised
    if amp >= 0.60:
        return "surprised" if ("？" in t or "?" in t) else "angry"

    # 5. Active TRPG Wound/SAN baseline hint (when injured or low SAN)
    if session_hint in VALID_EMOTIONS and session_hint != "calm":
        return session_hint

    return "calm"


def compile_emotional_plan(
    raw_text: str,
    slider_pct: int,
    asr_emotion: str = "",
    acoustic_intensity: float = 0.3,
    session_overlay: Optional[Dict[str, Any]] = None,
) -> EmotionalPlan:
    """Compile ASR transcript + `0-100%` slider + TRPG session state into an exact acting plan."""
    ov = session_overlay or {}
    t = (raw_text or "").strip()
    floor = int(ov.get("slider_floor", 0)) if slider_pct > 0 else 0
    eff = max(1, min(100, max(int(slider_pct), floor)))
    norm = eff / 100.0
    tier = 1 if eff <= 35 else (2 if eff <= 74 else 3)
    is_low_san = bool(ov.get("is_low_san", False))
    speed_delta = float(ov.get("speed_delta", 0.0))

    # Detect special deadpan vocalization keywords first (priority: cry/whimper/laugh/gasp)
    kw_kind = ""
    kw_re: Optional[re.Pattern[str]] = None
    if _WHIMPER_RE.search(t):
        kw_kind, kw_re = "whimper", _WHIMPER_RE
    elif _CRY_RE.search(t):
        kw_kind, kw_re = "cry", _CRY_RE
    elif _LAUGH_RE.search(t):
        kw_kind, kw_re = "laugh", _LAUGH_RE
    elif _GASP_SIGH_RE.search(t):
        kw_kind, kw_re = "gasp", _GASP_SIGH_RE

    if kw_kind and kw_re is not None:
        rem = _STRIP_PUNCT_RE.sub("", kw_re.sub("", t))
        # Pure keyword utterance (e.g. player deadpan read "哈哈哈哈", "呜呜呜", "嘤嘤嘤")
        if len(rem) <= 1:
            if kw_kind == "laugh":
                emo = "fearful" if (is_low_san and tier >= 2) else "happy"
                scripts = {
                    1: "(chuckle) 呵……哈哈……",
                    2: "(laughs) 哈哈哈！哈哈……",
                    3: "(laughs) 哈哈哈哈！(gasps) 哈哈哈……" if not is_low_san else "(laughs) 呵呵……哈哈哈哈！(gasps) 哈哈……",
                }
                return EmotionalPlan(
                    raw_text=t,
                    spoken_text=scripts[tier],
                    keyword_kind="laugh",
                    is_pure_keyword=True,
                    tier=tier,
                    effective_slider=eff,
                    emotion=emo,
                    vol=round(0.75 + 0.55 * norm, 2),
                    speed=round(1.0 + 0.08 * norm + speed_delta, 2),
                    pitch_delta=1 if tier == 3 else 0,
                    lead_in_clip_kind="laugh",
                )

            if kw_kind == "cry":
                emo = "fearful" if (is_low_san and tier == 3) else "sad"
                scripts = {
                    1: "(sighs) 呜……<#0.20#>嗯……呜……",
                    2: "(gasps) 呜……<#0.15#>呜呜……(sighs) 呜……",
                    3: "(gasps) 呜啊……<#0.12#>呜呜呜……(pant) 呜呜……(sighs)",
                }
                return EmotionalPlan(
                    raw_text=t,
                    spoken_text=scripts[tier],
                    keyword_kind="cry",
                    is_pure_keyword=True,
                    tier=tier,
                    effective_slider=eff,
                    emotion=emo,
                    vol=round(0.76 + 0.50 * norm, 2),
                    speed=round(0.95 - 0.08 * norm + speed_delta, 2),
                    pitch_delta=1 if tier == 3 else 0,
                    lead_in_clip_kind="cry",
                )

            if kw_kind == "whimper":
                emo = "fearful" if is_low_san else "sad"
                scripts = {
                    1: "(sighs) 嘤……<#0.18#>嗯……",
                    2: "(gasps) 嘤……<#0.14#>嘤嘤……(sighs)",
                    3: "(gasps) 嘤啊……<#0.10#>嘤嘤嘤……(pant) 呜……",
                }
                return EmotionalPlan(
                    raw_text=t,
                    spoken_text=scripts[tier],
                    keyword_kind="whimper",
                    is_pure_keyword=True,
                    tier=tier,
                    effective_slider=eff,
                    emotion=emo,
                    vol=round(0.75 + 0.48 * norm, 2),
                    speed=round(0.96 - 0.05 * norm + speed_delta, 2),
                    pitch_delta=1 if tier >= 2 else 0,
                    lead_in_clip_kind="whimper",
                )

            # Pure sigh / gasp
            return EmotionalPlan(
                raw_text=t,
                spoken_text="(sighs) 唉……" if "唉" in t or "叹" in t else "(gasps) 嘶……啊……",
                keyword_kind="gasp",
                is_pure_keyword=True,
                tier=tier,
                effective_slider=eff,
                emotion="sad" if ("唉" in t or "叹" in t) else "fearful",
                vol=round(0.80 + 0.35 * norm, 2),
                speed=0.92,
                pitch_delta=0,
                lead_in_clip_kind="",
            )

        # Mixed keyword + dialogue (e.g. "哈哈哈这也太离谱了吧" / "呜呜呜你别过来")
        # Replace literal deadpan keyword tokens with natural acting interjections while keeping dialogue 100% verbatim!
        if kw_kind == "laugh":
            tag = "(chuckle) " if tier == 1 else "(laughs) "
            cleaned_dialogue = kw_re.sub(tag, t).strip()
            emo = "fearful" if (is_low_san and tier == 3) else "happy"
            if tier == 3 and cleaned_dialogue[-1:] not in ("！", "!", "？", "?"):
                cleaned_dialogue = cleaned_dialogue.rstrip("。.") + "！"
            return EmotionalPlan(
                raw_text=t,
                spoken_text=cleaned_dialogue,
                keyword_kind="laugh",
                is_pure_keyword=False,
                tier=tier,
                effective_slider=eff,
                emotion=emo,
                vol=round(0.90 + 0.42 * norm, 2),
                speed=round(1.02 + 0.08 * norm + speed_delta, 2),
                pitch_delta=1 if tier == 3 else 0,
                lead_in_clip_kind="laugh" if tier >= 2 else "",
            )

        if kw_kind in ("cry", "whimper"):
            tag = "(sighs) " if tier == 1 else "(gasps) 呜……<#0.16#> "
            cleaned_dialogue = kw_re.sub(tag, t).strip()
            if tier == 3:
                cleaned_dialogue = f"{cleaned_dialogue} (pant)"
            emo = "fearful" if is_low_san else "sad"
            return EmotionalPlan(
                raw_text=t,
                spoken_text=cleaned_dialogue,
                keyword_kind=kw_kind,
                is_pure_keyword=False,
                tier=tier,
                effective_slider=eff,
                emotion=emo,
                vol=round(0.88 + 0.38 * norm, 2),
                speed=round(0.96 - 0.07 * norm + speed_delta, 2),
                pitch_delta=1 if tier == 3 else 0,
                lead_in_clip_kind=kw_kind if tier >= 2 else "",
            )

        cleaned_dialogue = kw_re.sub("(sighs) ", t).strip()
        return EmotionalPlan(
            raw_text=t,
            spoken_text=cleaned_dialogue,
            keyword_kind="gasp",
            is_pure_keyword=False,
            tier=tier,
            effective_slider=eff,
            emotion=infer_dialogue_emotion(cleaned_dialogue, asr_emotion, acoustic_intensity, str(ov.get("emotion_hint", "calm")), eff),
            vol=round(0.88 + 0.32 * norm, 2),
            speed=round(0.96 + speed_delta, 2),
            pitch_delta=0,
            lead_in_clip_kind="",
        )

    # Normal dialogue (no literal onomatopoeia keyword): keep words/numbers 100% verbatim, scale acting with slider
    emo = infer_dialogue_emotion(t, asr_emotion, acoustic_intensity, str(ov.get("emotion_hint", "calm")), eff)
    spoken = t
    extra_interj = str(ov.get("extra_interjection", ""))

    if tier == 2:
        if extra_interj and not spoken.startswith("("):
            spoken = f"{extra_interj} {spoken}"
        elif emo == "fearful" and not spoken.startswith("("):
            spoken = f"(gasps) {spoken}"
        elif emo == "sad" and not spoken.startswith("("):
            spoken = f"(sighs) {spoken}"
    elif tier == 3:
        if emo == "fearful":
            if "，" in spoken:
                spoken = spoken.replace("，", "……<#0.18#>", 1)
            spoken = f"(gasps) {spoken}"
        elif emo == "sad":
            if "，" in spoken:
                spoken = spoken.replace("，", "……<#0.22#>", 1)
            spoken = f"(gasps) {spoken} (sighs)"
        elif emo == "angry":
            if spoken and spoken[-1] not in ("！", "!", "？", "?"):
                spoken = spoken.rstrip("。.") + "！"
        elif emo == "happy":
            spoken = f"(chuckle) {spoken}"
            if spoken[-1] not in ("！", "!", "？", "?"):
                spoken = spoken.rstrip("。.") + "！"
        if extra_interj and extra_interj not in spoken:
            spoken = f"{extra_interj} {spoken}"

    spd = 1.0 + speed_delta
    if emo in ("angry", "happy", "surprised"):
        spd += 0.08 * norm
    elif emo == "sad":
        spd -= 0.08 * norm
    pitch_d = 1 if (tier == 3 and emo in ("angry", "surprised", "fearful", "happy")) else 0

    return EmotionalPlan(
        raw_text=t,
        spoken_text=spoken,
        keyword_kind="",
        is_pure_keyword=False,
        tier=tier,
        effective_slider=eff,
        emotion=emo,
        vol=round(0.90 + 0.42 * norm, 2),
        speed=round(max(0.80, min(1.22, spd)), 2),
        pitch_delta=pitch_d,
        lead_in_clip_kind="",
    )


def _downsample_48k_to_16k(pcm_48k: np.ndarray) -> np.ndarray:
    if len(pcm_48k) == 0:
        return np.zeros(0, dtype=np.float32)
    try:
        from scipy.signal import resample_poly

        return resample_poly(pcm_48k, 1, 3).astype(np.float32)
    except Exception:
        if len(pcm_48k) >= 3:
            filt = np.convolve(pcm_48k, np.array([0.25, 0.5, 0.25], dtype=np.float32), mode="same")
            return filt[::3].astype(np.float32)
        return pcm_48k[::3].astype(np.float32)


def _upsample_24k_to_48k(pcm_24k: np.ndarray) -> np.ndarray:
    n = len(pcm_24k)
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    try:
        from scipy.signal import resample_poly

        return resample_poly(pcm_24k, 2, 1).astype(np.float32)
    except Exception:
        out = np.empty(n * 2, dtype=np.float32)
        out[0::2] = pcm_24k
        if n > 1:
            out[1:-1:2] = 0.5 * (pcm_24k[:-1] + pcm_24k[1:])
        out[-1] = pcm_24k[-1]
        return out


def transcribe_utterance_16k(pcm_16k: np.ndarray) -> Tuple[str, str]:
    """Fast Chinese ASR via DashScope `qwen3-asr-flash` (~500ms + emotion), with Gemini fallback."""
    wav_bytes = float32_to_wav_bytes(pcm_16k, sample_rate=16000)
    b64 = base64.b64encode(wav_bytes).decode("ascii")

    ds_key = load_api_key("DASHSCOPE_API_KEY")
    if ds_key:
        try:
            payload = {
                "model": "qwen3-asr-flash",
                "input": {"messages": [{"role": "user", "content": [{"audio": f"data:audio/wav;base64,{b64}"}]}]},
                "parameters": {"asr_options": {"enable_itn": True}},
            }
            req = urllib.request.Request(
                "https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation",
                data=json.dumps(payload).encode("utf-8"),
                method="POST",
                headers={"Authorization": f"Bearer {ds_key}", "Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=8.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            msg = ((data.get("output") or {}).get("choices") or [{}])[0].get("message") or {}
            content = msg.get("content") or []
            text = ""
            if isinstance(content, list) and content:
                text = str(content[0].get("text") or "").strip()
            elif isinstance(content, str):
                text = content.strip()
            emo = "calm"
            for ann in msg.get("annotations") or []:
                if isinstance(ann, dict) and ann.get("emotion"):
                    emo = str(ann["emotion"]).lower()
                    break
            return text, emo
        except Exception as exc:
            print("[emotion-engine] DashScope ASR fallback:", exc)

    gem_key = load_api_key("GEMINI_API_KEY")
    if gem_key:
        try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={gem_key}"
            payload = {
                "contents": [
                    {
                        "parts": [
                            {
                                "text": (
                                    "逐字听写这段简体中文语音（包括“哈哈哈”“呜呜呜”“嘤嘤嘤”“唉”等拟声词也如实写出）。"
                                    "只输出听到的文字，不要加引号或解释；若只有杂音或静音则输出空字符串。"
                                )
                            },
                            {"inlineData": {"mimeType": "audio/wav", "data": b64}},
                        ]
                    }
                ],
                "generationConfig": {"temperature": 0.0, "maxOutputTokens": 180},
            }
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                method="POST",
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=8.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            parts = (((data.get("candidates") or [{}])[0].get("content") or {}).get("parts")) or []
            if parts and parts[0].get("text"):
                return str(parts[0]["text"]).strip().strip('"').strip("'"), "calm"
        except Exception as exc:
            print("[emotion-engine] Gemini ASR error:", exc)

    return "", "calm"


def synthesize_minimax_pcm_48k(
    spoken_text: str,
    voice_id: str,
    emotion: str = "calm",
    speed: float = 1.0,
    vol: float = 1.0,
    pitch: int = 0,
) -> Optional[np.ndarray]:
    """Synthesize expressive Mandarin speech directly as 24kHz->48kHz PCM via MiniMax `speech-2.6-turbo`."""
    mm_key = load_api_key("MINIMAX_API_KEY")
    if not mm_key or not spoken_text.strip():
        return None
    emo = emotion if emotion in VALID_EMOTIONS else "calm"
    payload = {
        "model": "speech-2.6-turbo",
        "text": spoken_text,
        "stream": False,
        "voice_setting": {
            "voice_id": voice_id,
            "speed": float(np.clip(speed, 0.75, 1.35)),
            "vol": float(np.clip(vol, 0.50, 1.80)),
            "pitch": int(np.clip(pitch, -6, 6)),
            "emotion": emo,
        },
        "audio_setting": {
            "sample_rate": 24000,
            "format": "pcm",
            "channel": 1,
        },
        "language_boost": "Chinese",
    }
    req = urllib.request.Request(
        "https://api.minimaxi.com/v1/t2a_v2",
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={"Authorization": f"Bearer {mm_key}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=12.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    base_resp = data.get("base_resp") or {}
    if base_resp.get("status_code", 0) != 0:
        raise RuntimeError(f"MiniMax TTS error: {base_resp}")
    audio_hex = (data.get("data") or {}).get("audio") or ""
    if not audio_hex:
        return None
    raw_bytes = bytes.fromhex(audio_hex)
    even = (len(raw_bytes) // 2) * 2
    pcm_24k = np.frombuffer(raw_bytes[:even], dtype=np.int16).astype(np.float32) / 32768.0
    return _upsample_24k_to_48k(pcm_24k)


def synthesize_elevenlabs_pcm_48k(
    spoken_text: str,
    voice_id: str,
    slider_pct: int,
    emotion: str = "calm",
) -> Optional[np.ndarray]:
    """Synthesize emotional TTS directly on a custom forged/cloned ElevenLabs `voice_id`.

    Follows 8766 (`rp-voice-proxy`): Voice-Design (`ttv_v3`) voices MUST run on `eleven_v3`
    (`stability=0.5`, native `[laughs]`/`[sighs]`/`[gasps]` acting tags, `language_code='zh'`)
    so timbre never flips male/female and Chinese laughs/dialogue have authentic emotion without foreign accent.
    """
    el_key = load_api_key("ELEVENLABS_API_KEY")
    if not el_key or not voice_id:
        return None

    # Convert MiniMax-style interjections `(laughs)` -> `eleven_v3` native `[laughs]` acting tags
    tag_conv = {
        "(laughs)": "[laughs]",
        "(chuckle)": "[chuckles]",
        "(sighs)": "[sighs]",
        "(gasps)": "[gasps]",
        "(pant)": "[pants]",
        "(groans)": "[groans]",
    }
    acted = re.sub(r"<#[0-9.]+#>", "……", spoken_text)
    for src_t, dst_t in tag_conv.items():
        acted = acted.replace(src_t, dst_t)
    acted = re.sub(r"\s+", " ", acted).strip() or "哼……"

    if "[" not in acted and emotion in ("happy", "sad", "angry", "fearful", "surprised"):
        emo_tag = {
            "happy": "[excited]",
            "sad": "[sighs]",
            "angry": "[forceful]",
            "fearful": "[nervous]",
            "surprised": "[gasps]",
        }.get(emotion, "")
        if emo_tag:
            acted = f"{emo_tag} {acted}"

    has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in acted)
    pure_ascii = bool(re.search(r"[A-Za-z]{2,}", re.sub(r"\[[^\]]+\]", "", acted))) and not has_cjk
    is_zh = has_cjk or not pure_ascii

    # Primary: `eleven_v3` (timbre-locked for ttv_v3 generated voices + supports `[laughs]`/`[sighs]` tags!)
    v3_payload: Dict[str, Any] = {
        "text": acted,
        "model_id": "eleven_v3",
        "voice_settings": {
            "stability": 0.5,  # eleven_v3 strictly accepts 0.0 / 0.5 / 1.0
            "similarity_boost": 0.85,
        },
    }
    if is_zh:
        v3_payload["language_code"] = "zh"

    raw_bytes = b""
    try:
        req = urllib.request.Request(
            f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}?output_format=pcm_24000",
            data=json.dumps(v3_payload).encode("utf-8"),
            method="POST",
            headers={"xi-api-key": el_key, "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=16.0) as resp:
            raw_bytes = resp.read()
    except Exception as v3_exc:
        # Fallback for older cloned voices if eleven_v3 rejects
        print("[emotion-engine] eleven_v3 fallback to eleven_flash_v2_5:", v3_exc)
        clean_fb = re.sub(r"\[[^\]]+\]", "", acted).strip() or "哼……"
        norm = max(0.0, min(1.0, slider_pct / 100.0))
        fb_payload: Dict[str, Any] = {
            "text": clean_fb,
            "model_id": "eleven_flash_v2_5",
            "voice_settings": {
                "stability": round(float(np.clip(0.60 - 0.20 * norm, 0.38, 0.75)), 2),
                "similarity_boost": 0.84,
                "style": round(float(np.clip(0.25 + 0.60 * norm, 0.10, 0.90)), 2),
                "use_speaker_boost": True,
            },
        }
        if is_zh:
            fb_payload["language_code"] = "zh"
        req_fb = urllib.request.Request(
            f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}?output_format=pcm_24000",
            data=json.dumps(fb_payload).encode("utf-8"),
            method="POST",
            headers={"xi-api-key": el_key, "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req_fb, timeout=14.0) as resp:
            raw_bytes = resp.read()

    even = (len(raw_bytes) // 2) * 2
    if even == 0:
        return None
    pcm_24k = np.frombuffer(raw_bytes[:even], dtype=np.int16).astype(np.float32) / 32768.0
    return _upsample_24k_to_48k(pcm_24k)


def _offline_fallback_vocalization_48k(kind: str, tier: int, f0_hz: float = 210.0, sr: int = 48000) -> np.ndarray:
    """Pure-numpy offline fallback vocalization envelope if network is disconnected."""
    dur = {1: 0.55, 2: 1.05, 3: 1.55}.get(tier, 0.95)
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
    burst_rate = 4.6 if kind == "laugh" else (2.4 if kind == "cry" else 3.2)
    pitch_curve = f0_hz * (1.0 + (0.12 if kind == "laugh" else -0.10) * np.sin(2.0 * math.pi * burst_rate * t))
    phase = 2.0 * math.pi * np.cumsum(pitch_curve) / sr
    harmonic = 0.55 * np.sin(phase) + 0.28 * np.sin(2.0 * phase) + 0.14 * np.sin(3.0 * phase)
    env = np.maximum(0.0, np.sin(math.pi * burst_rate * t)) ** (1.4 if kind == "laugh" else 0.8)
    decay = np.exp(-1.1 * t / dur)
    gain = {1: 0.22, 2: 0.38, 3: 0.55}.get(tier, 0.35)
    sig = (harmonic * env * decay * gain).astype(np.float32)
    fade = min(int(0.025 * sr), len(sig) // 4)
    if fade > 1:
        sig[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        sig[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return sig


def shape_slot_laugh_clip(
    raw_clip_48k: np.ndarray,
    tier: int,
    effective_slider: int,
    is_low_san: bool = False,
    sr: int = 48000,
) -> np.ndarray:
    """Shape a slot's authentic 48kHz laugh clip into Tier 1 (chuckle), Tier 2 (natural), or Tier 3 (belly/manic)."""
    norm = max(0.05, min(1.0, effective_slider / 100.0))
    if tier == 1:
        max_len = min(len(raw_clip_48k), int(0.68 * sr))
        seg = raw_clip_48k[:max_len].copy() * (0.52 + 0.30 * norm)
    elif tier == 2:
        max_len = min(len(raw_clip_48k), int(1.35 * sr))
        seg = raw_clip_48k[:max_len].copy() * (0.78 + 0.22 * norm)
    else:
        seg = raw_clip_48k.copy() * (0.95 + 0.25 * norm)
        if is_low_san and len(seg) > 2000:
            # Subtle pitch instability + eerie echo tail for low-SAN manic laugh
            t_idx = np.arange(len(seg), dtype=np.float32)
            wobble = t_idx + 28.0 * np.sin(2.0 * math.pi * 6.2 * t_idx / sr)
            seg = np.interp(np.clip(wobble, 0, len(seg) - 1), t_idx, seg).astype(np.float32)
            delay = int(0.068 * sr)
            if len(seg) > delay:
                seg[delay:] += 0.26 * seg[:-delay]
        seg = np.tanh(seg * 1.25) * 0.88

    fade = min(int(0.028 * sr), max(1, len(seg) // 5))
    if fade > 1:
        seg[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        seg[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return np.clip(seg, -0.90, 0.90).astype(np.float32)


class EmotionEngine:
    """End-to-end phrase acting + deadpan keyword performance engine with RVC timbre lock."""

    def __init__(self, vad_model_path: Optional[str] = None) -> None:
        self.vad = SileroVadGate(vad_model_path)
        self._kw_cache: Dict[Tuple[str, str, int, bool], np.ndarray] = {}
        self._cache_lock = threading.Lock()
        self.last_transcript: str = ""
        self.last_emotion: str = "calm"
        self.last_keyword: str = ""
        self.last_latency_ms: float = 0.0

    def _lock_character_timbre(
        self,
        pcm_48k: np.ndarray,
        slot: Any,
        neural_slots: set[str],
        rvc_worker: Any = None,
        post_fx_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        gender_bank: str = "female",
    ) -> np.ndarray:
        """Pass acted TTS audio through the active slot's RVC model or character DSP FX."""
        sid = slot.slot_id
        out = pcm_48k
        if (
            rvc_worker is not None
            and sid in neural_slots
            and hasattr(rvc_worker, "convert_utterance_48k")
            and rvc_worker.has_slot(sid)
        ):
            # Base TTS already matches target gender/age register; raise goblin further in female bank
            if sid == "goblin":
                rvc_shift = 5.0 if gender_bank == "female" else 4.0
            elif sid == "frost_deathlord":
                rvc_shift = -1.0
            else:
                rvc_shift = 0.0
            out = rvc_worker.convert_utterance_48k(out, slot_id=sid, pitch_shift_st=rvc_shift - 2 if sid == "husband_custom" else rvc_shift)
            if sid == "frost_deathlord" and post_fx_fn is not None:
                out = post_fx_fn(out)
        elif post_fx_fn is not None and not slot.elevenlabs_voice_id:
            out = post_fx_fn(out)

        pk = float(np.max(np.abs(out)) + 1e-6)
        if pk > 0.02:
            target_pk = min(0.86, max(0.45, pk))
            out = out * (target_pk / pk)
        return np.clip(out, -0.90, 0.90).astype(np.float32)

    def synthesize_from_plan(
        self,
        plan: EmotionalPlan,
        slot: Any,
        neural_slots: set[str],
        rvc_worker: Any = None,
        post_fx_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        is_low_san: bool = False,
        gender_bank: str = "female",
    ) -> Optional[np.ndarray]:
        """Synthesize 48kHz character-locked audio from a compiled `EmotionalPlan` (always dynamic TTS, never static demo WAV)."""
        sid = slot.slot_id

        # Synthesize expressive vocalization via ElevenLabs (if custom ElevenLabs voice) or MiniMax speech-2.6-turbo
        pcm_48k: Optional[np.ndarray] = None
        if sid == "custom_forged" and getattr(slot, "elevenlabs_voice_id", ""):
            try:
                pcm_48k = synthesize_elevenlabs_pcm_48k(
                    plan.spoken_text,
                    slot.elevenlabs_voice_id,
                    plan.effective_slider,
                    emotion=plan.emotion,
                )
            except Exception as exc:
                print("[emotion-engine] ElevenLabs TTS fallback:", exc)

        if pcm_48k is None:
            if sid == "goblin" and gender_bank == "female":
                mm_voice, base_pitch = ("qiaopi_mengmei", 2)
            else:
                mm_voice, base_pitch = SLOT_MINIMAX_VOICE.get(sid, ("female-shaonv", 0))
            try:
                pcm_48k = synthesize_minimax_pcm_48k(
                    spoken_text=plan.spoken_text,
                    voice_id=mm_voice,
                    emotion=plan.emotion,
                    speed=plan.speed,
                    vol=plan.vol,
                    pitch=base_pitch + plan.pitch_delta,
                )
            except Exception as exc:
                print("[emotion-engine] MiniMax TTS error:", exc)

        if pcm_48k is None:
            if plan.keyword_kind in ("laugh", "cry", "whimper", "gasp"):
                f0 = 135.0 if sid in ("man_young", "man_middle", "man_elder", "husband_custom", "frost_deathlord") else 225.0
                pcm_48k = _offline_fallback_vocalization_48k(plan.keyword_kind, plan.tier, f0_hz=f0)
            else:
                return None

        locked = self._lock_character_timbre(
            pcm_48k,
            slot=slot,
            neural_slots=neural_slots,
            rvc_worker=rvc_worker,
            post_fx_fn=post_fx_fn,
            gender_bank=gender_bank,
        )

        # Apply smooth 20ms cosine fade-in / fade-out so overlay never clicks at onset or release
        fade = min(int(0.020 * 48000), len(locked) // 6)
        if fade > 32:
            w = 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, fade, dtype=np.float32))
            locked = locked.copy()
            locked[:fade] *= w
            locked[-fade:] *= w[::-1]

        return locked

    def process_utterance_48k(
        self,
        utt_48k: np.ndarray,
        slider_pct: int,
        slot: Any,
        neural_slots: set[str],
        rvc_worker: Any = None,
        session_overlay: Optional[Dict[str, Any]] = None,
        post_fx_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        keyword_only: bool = False,
        gender_bank: str = "female",
    ) -> Tuple[Optional[np.ndarray], Optional[EmotionalPlan]]:
        """Full 8766 `acted_verbatim` ASR -> Emotion Compiler -> Character TTS (+ RVC timbre lock) pipeline."""
        import time as _time

        t0 = _time.perf_counter()
        pcm_16k = _downsample_48k_to_16k(utt_48k)
        has_speech, max_prob, _ = self.vad.analyze_16k(pcm_16k)
        if not has_speech:
            return None, None

        acoustic_intensity = compute_pcm_intensity_16k(pcm_16k)

        text, asr_emo = transcribe_utterance_16k(pcm_16k)
        clean_check = _STRIP_PUNCT_RE.sub("", text)
        if not clean_check:
            return None, None

        ov = session_overlay or {}
        eff_pct = slider_pct if slider_pct > 0 else 85
        plan = compile_emotional_plan(
            raw_text=text,
            slider_pct=eff_pct,
            asr_emotion=asr_emo,
            acoustic_intensity=acoustic_intensity,
            session_overlay=ov,
        )
        self.last_transcript = text
        self.last_emotion = plan.emotion
        self.last_keyword = plan.keyword_kind

        # CRITICAL: Do NOT turn normal speech or singing into TTS! Only emotional keywords trigger TTS overlay.
        if keyword_only and not plan.keyword_kind:
            self.last_latency_ms = round((_time.perf_counter() - t0) * 1000.0, 1)
            return None, plan

        # When overlaying onto live real-time voice filter, synthesize ONLY the emotional vocalization itself
        # so spoken dialogue words in a mixed sentence are never repeated twice.
        synth_plan = plan
        if keyword_only and not plan.is_pure_keyword and plan.keyword_kind:
            pure_token = {
                "laugh": "哈哈哈哈",
                "cry": "呜呜呜",
                "whimper": "嘤嘤嘤",
                "gasp": "唉",
            }.get(plan.keyword_kind, "哈哈哈")
            synth_plan = compile_emotional_plan(
                raw_text=pure_token,
                slider_pct=eff_pct,
                asr_emotion=asr_emo,
                acoustic_intensity=acoustic_intensity,
                session_overlay=ov,
            )

        out_48k = self.synthesize_from_plan(
            plan=synth_plan,
            slot=slot,
            neural_slots=neural_slots,
            rvc_worker=rvc_worker,
            post_fx_fn=post_fx_fn,
            is_low_san=bool(ov.get("is_low_san", False)),
            gender_bank=gender_bank,
        )
        self.last_latency_ms = round((_time.perf_counter() - t0) * 1000.0, 1)
        return out_48k, plan
