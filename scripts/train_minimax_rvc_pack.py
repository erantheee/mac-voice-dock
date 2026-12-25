#!/usr/bin/env python3
"""Automated MiniMax 32kHz Dataset Builder + Applio RVC v2 MPS Trainer + Live Hot-Mounter.

Trains genuine RVC v2 (ContentVec + RMVPE/FCPE F0 + HiFi-GAN NSF) `.pth` checkpoints for the
6 age/archetype presets using MiniMax `speech-2.6-turbo` reference voices, matching the exact
Applio training pipeline used for `goblin` and `lich_king`, and hot-reloads each finished
checkpoint into the live `http://127.0.0.1:8080` Voice Dock server.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
import wave
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from edge.dsp_pipeline import estimate_f0_yin  # noqa: E402
from edge.emotion_engine import load_api_key  # noqa: E402

RVC_LAB_DIR = Path("/Users/eranthe/Documents/audio/local-vc-bench/rvc-lab")
APPLIO_DIR = RVC_LAB_DIR / "Applio"
DATASET_ROOT = RVC_LAB_DIR / "dataset"

# Verified MiniMax 32kHz voice archetypes (status=0 verified)
ROLE_SPECS: Dict[str, Dict[str, object]] = {
    "girl_young": {
        "label": "少女 · 萝莉音",
        "voice_id": "qiaopi_mengmei",
        "pitch": 0,
        "speed": 1.0,
    },
    "woman_middle": {
        "label": "熟女 · 御姐音",
        "voice_id": "Chinese (Mandarin)_Mature_Woman",
        "pitch": -1,
        "speed": 0.98,
    },
    "woman_elder": {
        "label": "老妪 · 慈祥老奶",
        "voice_id": "Chinese (Mandarin)_Kind-hearted_Elder",
        "pitch": -1,
        "speed": 0.94,
    },
    "man_young": {
        "label": "少年 · 清澈正太",
        "voice_id": "clever_boy",
        "pitch": -1,
        "speed": 1.0,
    },
    "man_middle": {
        "label": "中年 · 冷峻低沉男",
        "voice_id": "lengdan_xiongzhang",
        "pitch": 0,
        "speed": 0.96,
    },
    "man_elder": {
        "label": "老者 · 沧桑老头",
        "voice_id": "Chinese (Mandarin)_Humorous_Elder",
        "pitch": -1,
        "speed": 0.94,
    },
}

# Phonetically balanced Mandarin corpus (~100s per role): covers all Mandarin initials (b/p/m/f/d/t/n/l/g/k/h/j/q/x/zh/ch/sh/r/z/c/s),
# finals, tones, conversational TRPG cadences, and sustained melodic open vowels so RVC learns clean singing & speech formants.
CORPUS_LINES: List[Tuple[str, str]] = [
    ("calm", "各位冒险者晚上好，欢迎来到风雪交加的北方酒馆，先坐下来烤烤火吧。"),
    ("calm", "这封羊皮卷上的封印已经裂开了，里面记录着三百年前遗失的古老坐标。"),
    ("happy", "太棒啦！没想到宝箱最底层真的藏着那枚紫水晶戒指，我们这次赚大发了！"),
    ("calm", "嘘，小声一点，走廊尽头的石门后面好像有铁链拖动的声音，千万别惊动守卫。"),
    ("surprised", "等等，你是说那个看起来平平无奇的钟表匠，竟然就是幕后的黑衣主教？"),
    ("sad", "雨下了整整一夜，城墙外的灯塔已经熄灭了，恐怕商队今晚赶不回来了。"),
    ("angry", "把契约书放下！这里不是你们可以随便撒野的地方，立刻离开我的视线！"),
    ("calm", "请帮我准备两份热汤、一块黑麦面包，再加一壶温好的苹果甜酒，谢谢。"),
    ("calm", "山谷里的雾气越来越浓了，指南针在这里会失灵，大家紧跟着前面的火把走。"),
    ("happy", "唱支歌吧，啦——啦——阿——伊——乌——哎——噢——，月光洒在安静的湖面上。"),
    ("calm", "一二三四五六七八九十，零点五秒的停顿也能听出呼吸和咬字的细节。"),
    ("fearful", "别回头，窗户外面好像有一双发着绿光的眼睛，快把蜡烛吹灭！"),
    ("calm", "春天的风吹过山坡上的野花，远处的风车慢慢转动，空气里全是青草的香气。"),
    ("calm", "如果要穿过这片荆棘森林，我们至少需要准备三天的干粮、绳索和解毒药剂。"),
    ("surprised", "天哪，这把生锈的短剑在月光底下居然浮现出了银白色的精灵铭文！"),
    ("calm", "知己知彼才能百战不殆，先把地图上的每一条暗道和出口都标记清楚。"),
    ("happy", "今天天气真舒服呀，阳光暖洋洋的，连屋顶上的小猫都在打哈欠呢。"),
    ("calm", "无论前方是深渊还是迷宫，只要同伴还在身边，就没有跨不过去的难关。"),
    ("sad", "那首老歌我已经很多年没有唱过了，每次想起那段往事，心里总有些怅然。"),
    ("calm", "深呼吸，放轻松，啊——噢——呜——衣——，让声音稳稳地从胸腔传出来。"),
    ("calm", "图书馆地下二层的禁书区需要两把铜钥匙同时转动，少一把都打不开机关。"),
    ("angry", "我早就警告过你不要碰那个祭坛，现在机关启动了，快想办法堵住缺口！"),
    ("calm", "星象仪指向北方偏东三十七度，潮汐退去之后，海底神殿的阶梯就会露出来。"),
    ("happy", "干杯！为了今晚的胜利，也为了明天即将启程的全新旅途，祝大家好运！"),
]


def synthesize_minimax_32k(mm_key: str, voice_id: str, text: str, emotion: str, pitch: int, speed: float) -> np.ndarray:
    payload = {
        "model": "speech-2.6-turbo",
        "text": text,
        "stream": False,
        "voice_setting": {
            "voice_id": voice_id,
            "speed": float(speed),
            "vol": 1.0,
            "pitch": int(pitch),
            "emotion": emotion,
        },
        "audio_setting": {
            "sample_rate": 32000,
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
    last_err: Exception | None = None
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=25.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            base_resp = data.get("base_resp") or {}
            code = base_resp.get("status_code", 0)
            if code == 1002:
                wait_s = 6.0 * (attempt + 1)
                print(f"[minimax] RPM rate limit on {voice_id}, sleeping {wait_s:.0f}s (retry {attempt+1}/5)...", flush=True)
                time.sleep(wait_s)
                last_err = RuntimeError(f"MiniMax error for {voice_id}: {base_resp}")
                continue
            if code != 0:
                raise RuntimeError(f"MiniMax error for {voice_id}: {base_resp}")
            hx = (data.get("data") or {}).get("audio") or ""
            raw = bytes.fromhex(hx)
            even = (len(raw) // 2) * 2
            time.sleep(3.2)
            return np.frombuffer(raw[:even], dtype=np.int16).astype(np.float32) / 32768.0
        except urllib.error.HTTPError as exc:
            if exc.code == 429:
                wait_s = 6.0 * (attempt + 1)
                print(f"[minimax] HTTP 429 on {voice_id}, sleeping {wait_s:.0f}s...", flush=True)
                time.sleep(wait_s)
                last_err = exc
                continue
            raise
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            wait_s = 4.0 * (attempt + 1)
            print(f"[minimax] Transient error on {voice_id} ({exc}), sleeping {wait_s:.0f}s...", flush=True)
            time.sleep(wait_s)
            last_err = exc
            continue
    raise last_err or RuntimeError(f"MiniMax failed after retries for {voice_id}")


def build_role_dataset(mm_key: str, slot_id: str, spec: Dict[str, object]) -> Tuple[Path, float, float]:
    role_dir = DATASET_ROOT / slot_id
    role_dir.mkdir(parents=True, exist_ok=True)
    voice_id = str(spec["voice_id"])
    pitch = int(spec["pitch"])
    speed = float(spec["speed"])

    total_sec = 0.0
    f0_vals: List[float] = []

    for idx, (emo, line) in enumerate(CORPUS_LINES):
        wav_path = role_dir / f"clip_{idx:02d}.wav"
        if wav_path.exists() and wav_path.stat().st_size > 16000:
            with wave.open(str(wav_path), "rb") as wf:
                pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        else:
            pcm = synthesize_minimax_32k(mm_key, voice_id, line, emo, pitch, speed)
            i16 = np.clip(pcm * 32767.0, -32768.0, 32767.0).astype(np.int16)
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(32000)
                wf.writeframes(i16.tobytes())

        total_sec += len(pcm) / 32000.0
        for off in range(0, max(0, len(pcm) - 1600), 1600):
            f = estimate_f0_yin(pcm[off : off + 1600], sr=32000, fmin=72.0, fmax=420.0)
            if 72.0 <= f <= 420.0:
                f0_vals.append(f)

    zip_path = DATASET_ROOT / f"{slot_id}_dataset_32k.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(role_dir.glob("*.wav")):
            zf.write(p, arcname=p.name)

    median_f0 = round(float(np.median(f0_vals)), 1) if f0_vals else 200.0
    return role_dir, round(total_sec, 1), median_f0


def train_role_applio(slot_id: str, dataset_dir: Path, epochs: int, batch_size: int) -> Path:
    env = os.environ.copy()
    env["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    env["OMP_NUM_THREADS"] = "4"
    py = sys.executable

    cmds = [
        [
            py, "core.py", "preprocess",
            "--model-name", slot_id,
            "--dataset-path", str(dataset_dir),
            "--sample-rate", "32000",
            "--cpu-cores", "4",
        ],
        [
            py, "core.py", "extract",
            "--model-name", slot_id,
            "--f0-method", "rmvpe",
            "--sample-rate", "32000",
            "--cpu-cores", "4",
        ],
        [
            py, "core.py", "train",
            "--model-name", slot_id,
            "--vocoder", "HiFi-GAN",
            "--save-every-epoch", "10",
            "--save-only-latest",
            "--save-every-weights",
            "--total-epoch", str(epochs),
            "--sample-rate", "32000",
            "--batch-size", str(batch_size),
            "--gpu", "0",
            "--pretrained",
        ],
    ]
    for cmd in cmds:
        print(f"[train-pack] Running ({slot_id}): {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, cwd=str(APPLIO_DIR), env=env, check=True)

    from edge.rvc_mps_worker import _pick_best_pth

    best = _pick_best_pth(APPLIO_DIR / "logs" / slot_id)
    if not best:
        raise RuntimeError(f"Training completed for {slot_id}, but no exported .pth found in logs/{slot_id}")
    return Path(best)


def hot_reload_live_server(slot_id: str, pth_path: Path, median_f0: float, server_url: str) -> None:
    payload = json.dumps({
        "slot_id": slot_id,
        "pth_path": str(pth_path),
        "target_f0_hz": median_f0,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{server_url.rstrip('/')}/api/reload_pth",
        data=payload,
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=15.0) as resp:
            print(f"[train-pack] Hot-mounted {slot_id} -> {resp.read().decode('utf-8')}", flush=True)
    except Exception as exc:
        print(f"[train-pack] Live hot-reload skipped ({exc}); checkpoint saved at {pth_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slots", default=",".join(ROLE_SPECS.keys()), help="Comma-separated slot_ids to build/train")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--only-dataset", action="store_true")
    ap.add_argument("--server-url", default="http://127.0.0.1:8080")
    args = ap.parse_args()

    mm_key = load_api_key("MINIMAX_API_KEY")
    if not mm_key:
        raise RuntimeError("MINIMAX_API_KEY not found in environment or .env")

    selected = [s.strip() for s in args.slots.split(",") if s.strip() in ROLE_SPECS]
    for sid in selected:
        t0 = time.time()
        spec = ROLE_SPECS[sid]
        print(f"\n=== [{sid}] {spec['label']} (MiniMax: {spec['voice_id']}) ===", flush=True)
        ds_dir, dur_s, med_f0 = build_role_dataset(mm_key, sid, spec)
        print(f"[{sid}] Dataset ready: {ds_dir} ({dur_s}s @ 32kHz, median F0={med_f0}Hz)", flush=True)
        if args.only_dataset:
            continue
        pth = train_role_applio(sid, ds_dir, epochs=args.epochs, batch_size=args.batch_size)
        print(f"[{sid}] Trained checkpoint ({time.time() - t0:.1f}s): {pth}", flush=True)
        hot_reload_live_server(sid, pth, med_f0, args.server_url)


if __name__ == "__main__":
    main()
