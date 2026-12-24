"""Zero-dependency ElevenLabs Voice Designer, IVC Cloner, Acoustic Profiler & STS Streamer.

Combines the 8766 (`rp-voice-proxy`) Voice Design UX (explicit target gender enforcement,
cross-gender reference audio pitch/formant pre-shifting, bilingual prompt expansion,
custom preview line, and saved-voice library) with 100% pure-stdlib `urllib.request`
so it runs natively on Khadas Edge2 without extra wheels.
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
import time
import urllib.error
import urllib.request
import uuid
import wave
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
BASE_URL = "https://api.elevenlabs.io"

STYLE_PRESET_PROMPTS: Dict[str, str] = {
    "male_young": (
        "Clear, natural young adult male voice in his early twenties, crisp bright baritone-tenor, "
        "clean vocal cord closure, energetic conversational cadence, zero robotic artifacts."
    ),
    "male_middle": (
        "Grounded, resonant mature middle-aged male voice in his late thirties, warm authoritative chest "
        "baritone, calm magnetic presence and natural human breath."
    ),
    "male_elder": (
        "Weathered, wise elderly man in his seventies, gravelly aged baritone with subtle natural vocal "
        "tremor, warm woody chest resonance and unhurried storytelling cadence."
    ),
    "female_young": (
        "Bright, lively young woman in her early twenties, clear airy soprano-mezzo timbre, "
        "expressive natural smile in the voice and crisp articulation."
    ),
    "female_middle": (
        "Poised, mature woman in her late thirties, rich grounded alto resonance, calm confident "
        "authority and smooth velvety vocal texture."
    ),
    "female_elder": (
        "Aged, expressive elderly woman in her seventies, warm raspy alto with gentle physiological "
        "age tremor, dry seasoned timbre and vivid storytelling presence."
    ),
    "frost_deathlord": (
        "Deep, menacing undead Lich King warlord voice, icy gravelly bass-baritone with massive chest "
        "resonance, slow commanding royal gravitas and chilling authority."
    ),
    "goblin": (
        "High-pitched, shrill, raspy and cunning fantasy goblin tinkerer merchant voice, pinched-throat "
        "nasal grit, fast sly greedy cackle and hyper-expressive gravelly bite."
    ),
    "pop_harmony": (
        "Polished modern pop lead vocalist with studio-grade clarity, silky controlled vibrato, "
        "warm chest-to-head mix and effortless melodic projection."
    ),
}

# Bilingual acoustic trait expansion dictionary (instant zero-latency fallback & enrichment)
_CN_TRAIT_MAP: List[tuple[str, str]] = [
    ("巫妖王", "menacing undead warlord bass-baritone with icy royal authority and deep chest resonance"),
    ("亡灵", "hollow undead gravelly resonance with chilling dark gravitas"),
    ("地精", "shrill pinched-throat raspy cunning goblin merchant with gritty nasal bite"),
    ("鱼人", "gurgling high-pitched raspy amphibious creature timbre"),
    ("少年", "youthful late-teens to early-twenties crisp energetic register"),
    ("青年", "clear vibrant young-adult register in early-to-mid twenties"),
    ("少女", "bright youthful lively young-woman timbre with airy clarity"),
    ("御姐", "cool poised confident mature alto with commanding elegance"),
    ("熟女", "warm grounded mature woman voice with velvety alto depth"),
    ("中年", "settled mature middle-aged resonance in late thirties to forties"),
    ("大叔", "magnetic mature middle-aged baritone with warm chest depth"),
    ("老年", "weathered elderly seventies voice with subtle natural age tremor and seasoned texture"),
    ("老者", "wise aged elder voice with dry woody resonance and unhurried gravitas"),
    ("老妇", "elderly grandmotherly voice with gentle raspy warmth and aged cadence"),
    ("老妪", "ancient raspy crone voice with dry creaky character"),
    ("苍老", "aged weathered vocal folds with realistic slight tremor"),
    ("低沉", "low-pitched grounded register with rich lower harmonics"),
    ("浑厚", "full-bodied resonant chest projection"),
    ("沙哑", "raspy husky vocal texture with audible breath grit"),
    ("嘶哑", "hoarse gritty strained vocal fold edge"),
    ("尖利", "shrill piercing upper-mid projection"),
    ("狡猾", "sly mischievous fast-talking cadence with scheming inflection"),
    ("磁性", "warm magnetic close-mic vocal presence"),
    ("温柔", "gentle warm intimate delivery with soft breath"),
    ("冷酷", "cold detached stoic delivery with sharp consonants"),
    ("歌手", "melodic studio vocalist projection with clean pitch control"),
]


def has_zh(text: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in (text or ""))


def load_env_key(name: str = "ELEVENLABS_API_KEY", env_path: str = ".env") -> str:
    val = os.getenv(name, "").strip()
    if val:
        return val
    candidates = [Path(env_path)]
    if env_path == ".env":
        candidates.extend([_REPO_ROOT / ".env", _REPO_ROOT.parent / "rp-voice-proxy" / ".env"])
    for p in candidates:
        if p.exists():
            try:
                for line in p.read_text(encoding="utf-8").splitlines():
                    s = line.strip()
                    if s.startswith(f"{name}="):
                        v = s.split("=", 1)[1].strip().strip('"').strip("'")
                        if v:
                            return v
            except Exception:
                continue
    return ""


def float32_to_wav_bytes(pcm: np.ndarray, sample_rate: int = 16000) -> bytes:
    pcm16 = np.clip(pcm * 32767.0, -32767.0, 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm16.tobytes())
    return buf.getvalue()


def wav_bytes_to_float32(wav_bytes: bytes) -> tuple[np.ndarray, int]:
    with wave.open(io.BytesIO(wav_bytes), "rb") as w:
        sr = w.getframerate()
        ch = w.getnchannels()
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        if ch > 1:
            pcm = pcm.reshape(-1, ch).mean(axis=1)
    return pcm, sr


def _http_json(method: str, path: str, payload: Optional[Dict[str, Any]], api_key: str, timeout: float = 60.0) -> Any:
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    last_exc: Optional[Exception] = None
    for attempt in range(3):
        req = urllib.request.Request(
            f"{BASE_URL}{path}",
            data=body,
            method=method,
            headers={
                "xi-api-key": api_key,
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
                return json.loads(raw.decode("utf-8")) if raw else {}
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:320]
            if exc.code == 429 and attempt < 2:
                time.sleep(0.8 * (attempt + 1))
                last_exc = RuntimeError(f"ElevenLabs HTTP {exc.code}: {detail}")
                continue
            raise RuntimeError(f"ElevenLabs HTTP {exc.code}: {detail}") from exc
    raise last_exc or RuntimeError("ElevenLabs request failed")


def _http_bytes(method: str, path: str, payload: Dict[str, Any], api_key: str, timeout: float = 60.0) -> bytes:
    last_exc: Optional[Exception] = None
    for attempt in range(3):
        req = urllib.request.Request(
            f"{BASE_URL}{path}",
            data=json.dumps(payload).encode("utf-8"),
            method=method,
            headers={
                "xi-api-key": api_key,
                "Content-Type": "application/json",
                "Accept": "audio/mpeg, audio/wav, application/octet-stream, */*",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:320]
            if exc.code == 429 and attempt < 2:
                time.sleep(0.8 * (attempt + 1))
                last_exc = RuntimeError(f"ElevenLabs TTS HTTP {exc.code}: {detail}")
                continue
            raise RuntimeError(f"ElevenLabs TTS HTTP {exc.code}: {detail}") from exc
    raise last_exc or RuntimeError("ElevenLabs TTS failed")


def _translate_prompt_via_gemini(raw_desc: str, target_gender: str, env_path: str = ".env") -> str:
    """Optional fast (<4s) Gemini translation of Chinese voice description into gender-locked English traits."""
    gem_key = load_env_key("GEMINI_API_KEY", env_path)
    if not gem_key or not has_zh(raw_desc):
        return ""
    sys_rule = (
        "Translate the Chinese character voice description into a concise English ElevenLabs Voice Design "
        "acoustic prompt (25-45 words). Strictly preserve the requested target gender: "
        f"{target_gender}. Focus on age, pitch register, vocal fold texture, resonance, and pacing. "
        "Output ONLY the English acoustic description."
    )
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={gem_key}"
    payload = {
        "contents": [{"parts": [{"text": f"{sys_rule}\nUser description: {raw_desc}"}]}],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 110},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=4.5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            cands = data.get("candidates") or []
            if cands:
                parts = ((cands[0].get("content") or {}).get("parts")) or []
                if parts and parts[0].get("text"):
                    return str(parts[0]["text"]).strip()
    except Exception:
        pass
    return ""


def build_elevenlabs_acoustic_prompt(
    voice_description: str,
    target_gender: str = "male",
    style_key: str = "",
    env_path: str = ".env",
) -> str:
    """8766-style gender-enforcing ElevenLabs Voice Design prompt builder (always >= 110 chars)."""
    g = (target_gender or "male").strip().lower()
    if g in ("male", "m", "男", "男声"):
        g_prefix = (
            "Strictly MALE voice (authentic masculine adult male vocal pitch and deep vocal-tract resonance, "
            "NOT female, natural native Mandarin and English pronunciation, zero robotic artifacts)."
        )
        g_norm = "male"
    elif g in ("creature", "monster", "非人", "怪物", "奇幻"):
        g_prefix = (
            "Distinctive fantasy character / non-human creature voice with vivid theatrical vocal texture, "
            "organic gravelly resonance and expressive acting cadence."
        )
        g_norm = "creature"
    else:
        g_prefix = (
            "Strictly FEMALE voice (authentic natural female vocal pitch and feminine vocal-tract resonance, "
            "NOT male, natural native Mandarin and English pronunciation, zero robotic artifacts)."
        )
        g_norm = "female"

    raw = (voice_description or "").strip()
    preset_base = STYLE_PRESET_PROMPTS.get(style_key, "")

    mapped_traits: List[str] = []
    for cn_kw, en_trait in _CN_TRAIT_MAP:
        if cn_kw in raw:
            mapped_traits.append(en_trait)

    gem_en = _translate_prompt_via_gemini(raw, g_norm, env_path=env_path) if has_zh(raw) else ""

    pieces = [g_prefix]
    if preset_base:
        pieces.append(preset_base)
    if gem_en:
        pieces.append(gem_en)
    elif mapped_traits:
        pieces.append("Acoustic traits: " + ", ".join(mapped_traits) + ".")
    if raw and not has_zh(raw):
        pieces.append(raw)
    elif raw and not gem_en and not mapped_traits:
        pieces.append(f"Expressive character timbre ({raw}) with clear articulation and natural breath.")

    full = " ".join(p.strip() for p in pieces if p.strip())
    if len(full) < 60:
        full += " Rich natural human vocal cord closure, studio close-mic clarity and expressive cadence."
    return full[:900]


def preshift_reference_wav(
    wav_16k_bytes: bytes,
    preshift_semitones: float = 0.0,
) -> bytes:
    """8766-style cross-gender voiceprint pre-shifter before ElevenLabs reference_audio_base64 fusion.

    Shifts pitch & vocal-tract formants together (via RubberBand when available, else clean resampling)
    so a female user forging a male voice (-4.5st) doesn't pull ElevenLabs back toward female pitch.
    """
    shift = float(np.clip(preshift_semitones, -8.0, 8.0))
    if not wav_16k_bytes or abs(shift) < 0.2:
        return wav_16k_bytes
    try:
        pcm, sr = wav_bytes_to_float32(wav_16k_bytes)
        if len(pcm) < 800:
            return wav_16k_bytes
        formant = float(np.clip(2.0 ** (shift / 24.0), 0.78, 1.28))
        try:
            from edge.rubberband_shifter import RubberBandStream
            rb = RubberBandStream(sample_rate=sr, finer_r3=False)
            out_chunks = []
            blk = 480
            for i in range(0, len(pcm), blk):
                seg = pcm[i : i + blk]
                if len(seg) < blk:
                    seg = np.pad(seg, (0, blk - len(seg)))
                out_chunks.append(rb.process(seg, shift, formant_scale=formant))
            shifted = np.concatenate(out_chunks)[: len(pcm)]
            if float(np.sqrt(np.mean(shifted * shifted))) > 1e-4:
                return float32_to_wav_bytes(shifted, sample_rate=sr)
        except Exception:
            pass
        # Pure-numpy asetrate-style pitch+formant shift fallback (changes length slightly, ideal for reference声底)
        ratio = 2.0 ** (shift / 12.0)
        x_old = np.arange(len(pcm), dtype=np.float64)
        x_new = np.linspace(0, len(pcm) - 1, max(1600, int(len(pcm) / ratio)))
        shifted = np.interp(x_new, x_old, pcm).astype(np.float32)
        return float32_to_wav_bytes(shifted[: sr * 15], sample_rate=sr)
    except Exception:
        return wav_16k_bytes


def build_preview_script(preview_text: str = "", prefer_zh: bool = True) -> str:
    """Ensure preview script satisfies ElevenLabs ttv_v3 >= 100 character requirement."""
    txt = (preview_text or "").strip()
    if len(txt) >= 105:
        return txt[:320]
    if prefer_zh or has_zh(txt):
        filler = (
            "先别乱动，听我口令再行动！这扇大门后面刚才绝对有动静，握紧你的武器，保持呼吸平稳，"
            "穿过这片风雪之后就没有回头路了，哈哈，今晚就让所有人听听我们真正的声音！"
        )
        merged = f"{txt}。{filler}" if txt else filler
        while len(merged) < 108:
            merged += "大家注意四周动静，随时准备出手！"
        return merged[:320]
    filler_en = (
        "Listen closely, friend! Our adventure begins right now—stay sharp, hold the line together, "
        "and let every shadow in this hall hear the true power of your voice tonight!"
    )
    merged_en = f"{txt} {filler_en}".strip() if txt else filler_en
    return merged_en[:320]


def design_voice_previews(
    voice_description: str,
    target_gender: str = "male",
    style_key: str = "",
    reference_wav_bytes: Optional[bytes] = None,
    preshift_semitones: float = 0.0,
    prompt_strength: float = 0.50,
    preview_text: str = "",
    prefer_zh: bool = True,
    api_key: str = "",
) -> Dict[str, Any]:
    """8766-style ElevenLabs /v1/text-to-voice/design (eleven_ttv_v3) -> returns 3 previews + expanded prompt."""
    key = api_key or load_env_key("ELEVENLABS_API_KEY")
    if not key:
        raise RuntimeError("Missing ELEVENLABS_API_KEY")

    expanded_desc = build_elevenlabs_acoustic_prompt(
        voice_description=voice_description,
        target_gender=target_gender,
        style_key=style_key,
    )
    script = build_preview_script(preview_text, prefer_zh=prefer_zh)

    payload: Dict[str, Any] = {
        "voice_description": expanded_desc,
        "model_id": "eleven_ttv_v3",
        "guidance_scale": 5.0,
        "should_enhance": False,
        "text": script,
    }
    if reference_wav_bytes:
        shifted_wav = preshift_reference_wav(reference_wav_bytes, preshift_semitones=preshift_semitones)
        payload["reference_audio_base64"] = base64.b64encode(shifted_wav).decode("ascii")
        payload["prompt_strength"] = max(0.15, min(0.85, float(prompt_strength)))
        payload["guidance_scale"] = 4.2

    res = _http_json("POST", "/v1/text-to-voice/design", payload, key, timeout=75.0)
    previews = [
        {
            "generated_voice_id": p["generated_voice_id"],
            "audio_base_64": p["audio_base_64"],
            "media_type": p.get("media_type", "audio/mpeg"),
            "duration_secs": p.get("duration_secs", 0.0),
        }
        for p in res.get("previews", [])
    ]
    return {
        "expanded_prompt": expanded_desc,
        "preshift_semitones": preshift_semitones,
        "previews": previews,
    }


def _free_temporary_voice_slot(api_key: str) -> bool:
    """Free 1 custom voice slot when 10/10 limit is reached, prioritizing temporary `Dock-*` voices first."""
    voices = _http_json("GET", "/v1/voices", None, api_key, timeout=15.0).get("voices", [])
    custom = [v for v in voices if v.get("category") in ("generated", "cloned")]
    if not custom:
        return False
    dock_temp = [v for v in custom if str(v.get("name", "")).startswith("Dock-")]
    victim = dock_temp[-1] if dock_temp else custom[-1]
    _http_json("DELETE", f"/v1/voices/{victim['voice_id']}", None, api_key, timeout=15.0)
    return True


def save_designed_voice(
    voice_name: str,
    voice_description: str,
    generated_voice_id: str,
    api_key: str = "",
) -> Dict[str, Any]:
    key = api_key or load_env_key("ELEVENLABS_API_KEY")
    if not key:
        raise RuntimeError("Missing ELEVENLABS_API_KEY")
    clean_desc = voice_description.strip()
    if len(clean_desc) < 25:
        clean_desc = f"{clean_desc} — custom character voice forged on Khadas AI Voice Dock."
    payload = {
        "voice_name": (voice_name or f"Dock-{int(time.time())}")[:60],
        "voice_description": clean_desc[:500],
        "generated_voice_id": generated_voice_id,
    }
    try:
        return _http_json("POST", "/v1/text-to-voice", payload, key, timeout=30.0)
    except RuntimeError as exc:
        if "voice_limit_reached" not in str(exc):
            raise
        if not _free_temporary_voice_slot(key):
            raise
        return _http_json("POST", "/v1/text-to-voice", payload, key, timeout=30.0)


def clone_voice_ivc(
    voice_name: str,
    audio_bytes: bytes,
    filename: str = "sample.wav",
    mime_type: str = "audio/wav",
    description: str = "Custom cloned voice from Khadas AI Voice Dock",
    api_key: str = "",
) -> Dict[str, Any]:
    """ElevenLabs Instant Voice Cloning (/v1/voices/add) via pure-stdlib multipart/form-data."""
    key = api_key or load_env_key("ELEVENLABS_API_KEY")
    if not key:
        raise RuntimeError("Missing ELEVENLABS_API_KEY")

    def _post_clone() -> Dict[str, Any]:
        boundary = f"----DockIVC{uuid.uuid4().hex}"
        parts: List[bytes] = []

        def _field(k: str, v: str) -> None:
            parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode("utf-8"))

        _field("name", (voice_name or f"DockClone-{int(time.time())}")[:60])
        _field("remove_background_noise", "true")
        _field("description", (description or "Custom cloned character voice")[:400])
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="files"; filename="{filename}"\r\n'
            f"Content-Type: {mime_type}\r\n\r\n".encode("utf-8")
            + audio_bytes
            + f"\r\n--{boundary}--\r\n".encode("utf-8")
        )
        req = urllib.request.Request(
            f"{BASE_URL}/v1/voices/add",
            data=b"".join(parts),
            method="POST",
            headers={
                "xi-api-key": key,
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "Accept": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=60.0) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:320]
            raise RuntimeError(f"ElevenLabs Clone HTTP {exc.code}: {detail}") from exc

    try:
        return _post_clone()
    except RuntimeError as exc:
        if "voice_limit_reached" not in str(exc):
            raise
        if not _free_temporary_voice_slot(key):
            raise
        return _post_clone()


def list_elevenlabs_voices(api_key: str = "") -> List[Dict[str, Any]]:
    """Return user's custom/cloned ElevenLabs voices first, followed by premade voices."""
    key = api_key or load_env_key("ELEVENLABS_API_KEY")
    if not key:
        return []
    voices = _http_json("GET", "/v1/voices", None, key, timeout=15.0).get("voices", [])
    voices.sort(key=lambda v: 0 if v.get("category") in ("generated", "cloned") else 1)
    out: List[Dict[str, Any]] = []
    for v in voices[:36]:
        lbl = v.get("labels") or {}
        cat = v.get("category", "premade")
        out.append({
            "voice_id": v.get("voice_id", ""),
            "name": v.get("name", ""),
            "category": cat,
            "gender": lbl.get("gender", ""),
            "age": lbl.get("age", ""),
            "preview_url": v.get("preview_url", ""),
        })
    return out


def synthesize_laugh_pcm(
    voice_id: str,
    target_sr: int = 48000,
    target_gender: str = "male",
    api_key: str = "",
) -> np.ndarray:
    """Synthesize an authentic expressive character laugh clip in 48kHz float32 PCM."""
    key = api_key or load_env_key("ELEVENLABS_API_KEY")
    if not key:
        raise RuntimeError("Missing ELEVENLABS_API_KEY")
    g = (target_gender or "").lower()
    if g == "creature":
        laugh_script = "[shrill raspy cackle] Hehehehe! Hahahaha!"
    elif g == "female":
        laugh_script = "[laughs naturally] Hahahaha! Haha!"
    else:
        laugh_script = "[hearty laugh] Hahahaha! Haha!"
    pcm_bytes = _http_bytes(
        "POST",
        f"/v1/text-to-speech/{voice_id}?output_format=pcm_24000",
        {
            "text": laugh_script,
            "model_id": "eleven_v3",
            "voice_settings": {"stability": 0.5, "similarity_boost": 0.88},
        },
        key,
        timeout=40.0,
    )
    arr_24k = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    pk = float(np.max(np.abs(arr_24k)) + 1e-6)
    arr_24k = np.clip(arr_24k * (0.72 / pk), -0.88, 0.88)
    if target_sr == 24000:
        return arr_24k
    x_old = np.arange(len(arr_24k), dtype=np.float64)
    x_new = np.linspace(0, max(1, len(arr_24k) - 1), int(len(arr_24k) * target_sr / 24000))
    return np.interp(x_new, x_old, arr_24k).astype(np.float32)


def synthesize_calibration_profile(
    voice_id: str,
    target_gender: str = "male",
    speaker_f0_hz: float = 205.0,
    api_key: str = "",
) -> Dict[str, float]:
    """Synthesize a short 24kHz PCM calibration phrase from `voice_id` and fit `<20ms` DSP parameters.

    Ensures selecting a forged ElevenLabs voice immediately configures realistic pitch, vocal-tract
    formant scaling, chest cut, and 2-band body/presence EQ on Khadas Edge2 even in `<20ms` offline mode.
    """
    from edge.dsp_pipeline import estimate_f0_yin

    key = api_key or load_env_key("ELEVENLABS_API_KEY")
    g = (target_gender or "male").lower()
    default_f0 = 122.0 if g == "male" else (225.0 if g == "female" else 165.0)
    measured_f0 = default_f0
    body_db = 2.5 if g == "male" else 0.0
    presence_db = 2.0

    if key:
        try:
            pcm_bytes = _http_bytes(
                "POST",
                f"/v1/text-to-speech/{voice_id}?output_format=pcm_24000",
                {
                    "text": "稳住呼吸，听清楚我现在说话的声音质感。",
                    "model_id": "eleven_flash_v2_5",
                    "language_code": "zh",
                    "voice_settings": {"stability": 0.55, "similarity_boost": 0.85},
                },
                key,
                timeout=20.0,
            )
            arr_24k = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
            ds_12k = arr_24k[::2]
            f0s: List[float] = []
            win = 480
            for i in range(0, len(ds_12k) - win, win):
                f0 = estimate_f0_yin(ds_12k[i : i + win], sr=12000, fmin=75.0, fmax=360.0)
                if f0 > 0:
                    f0s.append(f0)
            if f0s:
                measured_f0 = float(np.median(f0s))
            spec = np.abs(np.fft.rfft(arr_24k)) ** 2
            freqs = np.fft.rfftfreq(len(arr_24k), 1.0 / 24000.0)
            tot = float(np.sum(spec) + 1e-12)
            low_ratio = float(np.sum(spec[(freqs >= 80) & (freqs < 280)]) / tot)
            hi_ratio = float(np.sum(spec[(freqs >= 1800) & (freqs < 4500)]) / tot)
            body_db = float(np.clip((low_ratio - 0.25) * 14.0, -3.0, 4.5))
            presence_db = float(np.clip((hi_ratio - 0.08) * 18.0, -2.0, 4.5))
        except Exception:
            pass

    if g == "male":
        measured_f0 = float(np.clip(measured_f0, 92.0, 155.0))
    elif g == "female":
        measured_f0 = float(np.clip(measured_f0, 175.0, 285.0))
    else:
        measured_f0 = float(np.clip(measured_f0, 85.0, 340.0))

    base_f0 = speaker_f0_hz if 80.0 <= speaker_f0_hz <= 310.0 else 205.0
    shift_st = round(float(np.clip(12.0 * math.log2(measured_f0 / base_f0), -8.5, 8.5)), 2)
    formant = round(float(np.clip(2.0 ** (shift_st / 22.0), 0.80, 1.24)), 2)
    chest_cut = 75.0 if measured_f0 < 165.0 else (240.0 if measured_f0 > 265.0 else 115.0)
    return {
        "target_f0_hz": round(measured_f0, 1),
        "pitch_semitones": shift_st,
        "formant_scale": formant,
        "chest_cut_hz": chest_cut,
        "body_gain_db": round(body_db, 2),
        "presence_gain_db": round(presence_db, 2),
    }


def stream_sts_pcm_48k(
    voice_id: str,
    wav_16k_bytes: bytes,
    stability: float = 0.42,
    style: float = 0.35,
    api_key: str = "",
) -> Iterator[np.ndarray]:
    """Stream ElevenLabs Speech-to-Speech (`eleven_multilingual_sts_v2`) directly as 48kHz float32 PCM chunks."""
    key = api_key or load_env_key("ELEVENLABS_API_KEY")
    if not key:
        raise RuntimeError("Missing ELEVENLABS_API_KEY")

    boundary = f"----DockSTS{uuid.uuid4().hex}"
    parts: List[bytes] = []

    def _add(name: str, val: str) -> None:
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{val}\r\n'.encode("utf-8"))

    _add("model_id", "eleven_multilingual_sts_v2")
    _add("remove_background_noise", "true")
    _add(
        "voice_settings",
        json.dumps({
            "stability": round(float(np.clip(stability, 0.15, 0.85)), 2),
            "similarity_boost": 0.82,
            "style": round(float(np.clip(style, 0.0, 0.95)), 2),
            "use_speaker_boost": True,
        }),
    )
    parts.append(
        (
            f'--{boundary}\r\nContent-Disposition: form-data; name="audio"; filename="utterance.wav"\r\n'
            "Content-Type: audio/wav\r\n\r\n"
        ).encode("utf-8")
        + wav_16k_bytes
        + f"\r\n--{boundary}--\r\n".encode("utf-8")
    )

    req = urllib.request.Request(
        f"{BASE_URL}/v1/speech-to-speech/{voice_id}/stream?optimize_streaming_latency=4&output_format=pcm_24000",
        data=b"".join(parts),
        method="POST",
        headers={
            "xi-api-key": key,
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "Accept": "application/octet-stream",
        },
    )
    carry = b""
    with urllib.request.urlopen(req, timeout=30.0) as resp:
        while True:
            chunk = resp.read(4800)  # 100ms @ 24kHz 16-bit
            if not chunk:
                break
            buf = carry + chunk
            even_len = (len(buf) // 2) * 2
            carry = buf[even_len:]
            if even_len == 0:
                continue
            arr_24k = np.frombuffer(buf[:even_len], dtype=np.int16).astype(np.float32) / 32768.0
            # Fast exact 2x linear upsample 24kHz -> 48kHz
            n = len(arr_24k)
            out_48k = np.empty(n * 2, dtype=np.float32)
            out_48k[0::2] = arr_24k
            out_48k[1:-1:2] = 0.5 * (arr_24k[:-1] + arr_24k[1:])
            out_48k[-1] = arr_24k[-1]
            yield out_48k
