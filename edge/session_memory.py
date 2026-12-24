"""Pure-stdlib ephemeral TRPG SessionMemory & Wound Voice acoustic target calculator.

Tracks in-game HP, SAN, and status conditions strictly in RAM (zero disk writes,
instant privacy wipe via `reset_session`) for both macOS and Khadas Edge2.
"""

from __future__ import annotations

import re
import threading
import time
from typing import Any, Dict, List, Tuple

_LOCK = threading.Lock()
_SESSIONS: Dict[str, Dict[str, Any]] = {}
_TTL_SECONDS = 4 * 3600

_OOC_MARKERS = (
    "找一下我人物卡",
    "人物卡在哪",
    "稍等一下",
    "拿个外卖",
    "喝口水",
    "切一下麦",
    "测试一下麦克风",
)


def _prune_expired_locked() -> None:
    now = time.time()
    expired = [sid for sid, st in _SESSIONS.items() if (now - st.get("updated_at", 0.0)) > _TTL_SECONDS]
    for sid in expired:
        _SESSIONS.pop(sid, None)


def _get_or_create_locked(session_id: str = "default", hp_max: int = 10, san_max: int = 70) -> Dict[str, Any]:
    _prune_expired_locked()
    sid = (session_id or "default").strip() or "default"
    st = _SESSIONS.get(sid)
    if st is None:
        st = {
            "session_id": sid,
            "hp": {"current": hp_max, "max": hp_max},
            "san": {"current": san_max, "max": san_max},
            "conditions": [],
            "baseline_emotion": "calm",
            "recent_turns": [],
            "updated_at": time.time(),
        }
        _SESSIONS[sid] = st
    return st


def reset_session(session_id: str = "default", hp_max: int = 10, san_max: int = 70) -> Dict[str, Any]:
    """Wipe all ephemeral RAM state for `session_id` (`🧹 清空本局`)."""
    sid = (session_id or "default").strip() or "default"
    with _LOCK:
        _SESSIONS.pop(sid, None)
        _get_or_create_locked(sid, hp_max=hp_max, san_max=san_max)
    return get_session_snapshot(sid)


def _is_ooc_banter(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return True
    return any(m in t for m in _OOC_MARKERS)


def _recompute_baseline_locked(st: Dict[str, Any]) -> None:
    hp_ratio = st["hp"]["current"] / max(1, st["hp"]["max"])
    san_lost = st["san"]["max"] - st["san"]["current"]
    cond_txt = " ".join(st["conditions"])
    if hp_ratio <= 0.45 or any(k in cond_txt for k in ("重伤", "受伤", "失血", "骨折")):
        st["baseline_emotion"] = "sad" if hp_ratio <= 0.35 else "fearful"
    elif san_lost >= 10 or "疯狂" in cond_txt or "理智动摇" in cond_txt:
        st["baseline_emotion"] = "fearful"
    elif hp_ratio >= 0.85 and san_lost < 5 and not st["conditions"]:
        st["baseline_emotion"] = "calm"


def _apply_fast_state_rules_locked(st: Dict[str, Any], text: str) -> bool:
    """0ms deterministic extraction of CoC/TRPG HP/SAN/injury/healing events from speech or KP notes."""
    t = (text or "").strip()
    if not t or _is_ooc_banter(t):
        return False

    changed = False
    m_san_loss = re.search(r"(?:掉|扣|损失|减)了?\s*(\d{1,2})\s*点?\s*(?:SAN|san|理智)", t)
    if m_san_loss:
        delta = int(m_san_loss.group(1))
        st["san"]["current"] = max(0, st["san"]["current"] - delta)
        if delta >= 5 and "理智动摇" not in st["conditions"]:
            st["conditions"] = (st["conditions"] + ["理智动摇"])[-5:]
        changed = True
    elif any(k in t.upper() for k in ("SC失败", "SC 失败", "理智检定失败", "掉SAN", "掉 SAN", "疯狂发作", "临时疯狂")):
        st["san"]["current"] = max(0, st["san"]["current"] - 5)
        tag = "临时疯狂" if "疯狂" in t else "理智动摇"
        if tag not in st["conditions"]:
            st["conditions"] = (st["conditions"] + [tag])[-5:]
        changed = True

    m_hp_loss = re.search(r"(?:掉|扣|受了|减)了?\s*(\d{1,2})\s*点?\s*(?:HP|hp|血|生命|伤害)", t)
    m_hp_left = re.search(r"(?:只剩|还剩|剩)\s*(\d{1,2})\s*(?:点|滴)?\s*(?:HP|hp|血|生命)", t)
    if m_hp_loss:
        delta = int(m_hp_loss.group(1))
        st["hp"]["current"] = max(0, st["hp"]["current"] - delta)
        if st["hp"]["current"] <= st["hp"]["max"] // 2 and "受伤" not in st["conditions"]:
            st["conditions"] = (st["conditions"] + ["受伤"])[-5:]
        changed = True
    elif m_hp_left:
        st["hp"]["current"] = max(0, min(st["hp"]["max"], int(m_hp_left.group(1))))
        changed = True

    m_heal = re.search(r"(?:急救成功|医学成功|包扎|治疗|回复|恢复)\s*(?:了)?\s*(\d{1,2})?\s*(?:点|滴)?\s*(?:HP|hp|血)?", t)
    if m_heal and any(k in t for k in ("急救", "医学", "包扎", "治疗", "恢复", "回复")):
        heal = int(m_heal.group(1)) if m_heal.group(1) else 3
        st["hp"]["current"] = min(st["hp"]["max"], st["hp"]["current"] + heal)
        st["conditions"] = [c for c in st["conditions"] if c not in ("重伤", "受伤", "失血")]
        changed = True

    if any(k in t for k in ("重伤", "流血", "失血", "骨折", "被刺穿", "被砍中")):
        if "重伤" not in st["conditions"] and "受伤" not in st["conditions"]:
            st["conditions"] = (st["conditions"] + ["受伤"])[-5:]
        if not m_hp_loss and not m_hp_left:
            st["hp"]["current"] = max(1, st["hp"]["current"] - 2)
        changed = True

    if any(k in t for k in ("尸体", "触手", "不可名状", "怪物", "诡异", "血迹")):
        if st["baseline_emotion"] == "calm":
            st["baseline_emotion"] = "fearful"
            changed = True

    if changed:
        _recompute_baseline_locked(st)
    return changed


def apply_manual_event(
    session_id: str = "default",
    hp_delta: int = 0,
    san_delta: int = 0,
    add_condition: str = "",
    remove_condition: str = "",
    kp_note: str = "",
) -> Dict[str, Any]:
    """Apply manual HP/SAN delta, status tag, or KP note and return updated snapshot."""
    with _LOCK:
        st = _get_or_create_locked(session_id)
        if hp_delta:
            st["hp"]["current"] = max(0, min(st["hp"]["max"], st["hp"]["current"] + int(hp_delta)))
            if hp_delta > 0 and st["hp"]["current"] > st["hp"]["max"] // 2:
                st["conditions"] = [c for c in st["conditions"] if c not in ("受伤", "重伤")]
            elif hp_delta < 0 and st["hp"]["current"] <= st["hp"]["max"] // 2 and "受伤" not in st["conditions"]:
                st["conditions"] = (st["conditions"] + ["受伤"])[-5:]
        if san_delta:
            st["san"]["current"] = max(0, min(st["san"]["max"], st["san"]["current"] + int(san_delta)))
            san_lost = st["san"]["max"] - st["san"]["current"]
            if san_delta < 0 and san_lost >= 10 and "理智动摇" not in st["conditions"]:
                st["conditions"] = (st["conditions"] + ["理智动摇"])[-5:]
            elif san_delta > 0 and san_lost < 5:
                st["conditions"] = [c for c in st["conditions"] if c not in ("理智动摇", "临时疯狂")]
        if add_condition.strip():
            c = add_condition.strip()[:20]
            if c not in st["conditions"]:
                st["conditions"] = (st["conditions"] + [c])[-5:]
        if remove_condition.strip():
            rc = remove_condition.strip()
            st["conditions"] = [c for c in st["conditions"] if c != rc]
        if kp_note.strip():
            note = kp_note.strip()[:180]
            st["recent_turns"].append({"role": "kp", "text": note})
            st["recent_turns"] = st["recent_turns"][-8:]
            _apply_fast_state_rules_locked(st, note)
        _recompute_baseline_locked(st)
        st["updated_at"] = time.time()
    return get_session_snapshot(session_id)


def record_turn_fast(session_id: str, text: str, role: str = "pc") -> Tuple[Dict[str, Any], bool]:
    """Record a spoken turn and run 0ms TRPG rule extraction."""
    t = (text or "").strip()
    changed = False
    with _LOCK:
        st = _get_or_create_locked(session_id)
        if t and not _is_ooc_banter(t):
            st["recent_turns"].append({"role": role, "text": t[:180]})
            st["recent_turns"] = st["recent_turns"][-8:]
            changed = _apply_fast_state_rules_locked(st, t)
            st["updated_at"] = time.time()
    return get_session_snapshot(session_id), changed


def compute_wound_voice_targets(session_id: str = "default") -> Dict[str, Any]:
    """Translate live HP/SAN/conditions into smooth DSP & emotion-acting targets."""
    with _LOCK:
        st = _get_or_create_locked(session_id)
        hp_cur, hp_max = int(st["hp"]["current"]), max(1, int(st["hp"]["max"]))
        san_cur, san_max = int(st["san"]["current"]), max(1, int(st["san"]["max"]))
        conds: List[str] = list(st["conditions"])
        base_emo = str(st.get("baseline_emotion", "calm"))

    hp_ratio = hp_cur / hp_max
    san_lost = max(0, san_max - san_cur)
    san_loss_ratio = min(1.0, san_lost / max(15.0, san_max * 0.45))
    cond_txt = " ".join(conds)

    # 1. Pitch sag when wounded / low HP (down to -0.45st at 0 HP)
    wound_severity = max(0.0, (0.65 - hp_ratio) / 0.65) if hp_ratio < 0.65 else 0.0
    if any(k in cond_txt for k in ("重伤", "受伤", "失血", "骨折")):
        wound_severity = max(wound_severity, 0.45)
    pitch_delta_st = round(-0.45 * min(1.0, wound_severity), 3)

    # 2. Physiological vocal micro-tremor when SAN erodes or critically wounded
    tremor_boost = round(min(0.34, 0.26 * san_loss_ratio + 0.14 * wound_severity), 3)
    if "疯狂" in cond_txt:
        tremor_boost = max(tremor_boost, 0.30)

    # 3. Subtle dark psychological reverb tail on severe SAN loss
    reverb_boost = round(min(0.16, 0.16 * max(0.0, (san_lost - 6) / 20.0)), 3)

    # 4. Acting overlay for Emotion Slider & Keyword Trigger
    extra_interjection = ""
    speed_delta = 0.0
    slider_floor = 0
    emo_hint = base_emo

    if wound_severity >= 0.45:
        extra_interjection = "(pant)" if hp_ratio <= 0.35 else "(groans)"
        speed_delta = -0.07
        slider_floor = max(slider_floor, 55 if hp_ratio <= 0.35 else 38)
        if emo_hint == "calm":
            emo_hint = "sad"

    if san_lost >= 12 or "疯狂" in cond_txt:
        extra_interjection = extra_interjection or "(gasps)"
        slider_floor = max(slider_floor, 72)
        emo_hint = "fearful"
    elif san_lost >= 5 or "理智动摇" in cond_txt:
        extra_interjection = extra_interjection or "(gasps)"
        slider_floor = max(slider_floor, 42)
        if emo_hint == "calm":
            emo_hint = "fearful"

    return {
        "pitch_delta_st": pitch_delta_st,
        "tremor_boost": tremor_boost,
        "reverb_boost": reverb_boost,
        "emotion_hint": emo_hint,
        "extra_interjection": extra_interjection,
        "speed_delta": speed_delta,
        "slider_floor": slider_floor,
        "is_low_san": (san_lost >= 10 or "疯狂" in cond_txt or "理智动摇" in cond_txt),
        "is_wounded": (wound_severity >= 0.35),
        "hp_pct": int(round(hp_ratio * 100)),
        "san_lost": san_lost,
    }


def get_session_snapshot(session_id: str = "default") -> Dict[str, Any]:
    targets = compute_wound_voice_targets(session_id)
    with _LOCK:
        st = _get_or_create_locked(session_id)
        return {
            "session_id": st["session_id"],
            "hp": dict(st["hp"]),
            "san": dict(st["san"]),
            "conditions": list(st["conditions"]),
            "baseline_emotion": st["baseline_emotion"],
            "recent_turns": list(st["recent_turns"][-5:]),
            "wound_targets": targets,
        }
