"""Download or sync all 9 trained RVC v2 base models (.pth + .index) from GitHub Releases into `models/rvc/`.

Supports pulling from `erantheee/khadas-voice-dock` or `erantheee/mac-voice-dock` (`rvc-models-v1`)
via `gh release download` so any freshly cloned machine immediately mounts all 9 neural RVC voices.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEST_ROOT = REPO_ROOT / "models" / "rvc"

SLOT_ASSETS = {
    "girl_young": ("girl_young_30e_420s.pth", "girl_young.index"),
    "woman_middle": ("woman_middle_30e_420s.pth", "woman_middle.index"),
    "woman_elder": ("woman_elder_30e_510s.pth", "woman_elder.index"),
    "man_young": ("man_young_30e_360s.pth", "man_young.index"),
    "man_middle": ("man_middle_30e_420s.pth", "man_middle.index"),
    "man_elder": ("man_elder_25e_225s.pth", "man_elder.index"),
    "goblin": ("goblin_20e_160s.pth", "goblin.index"),
    "frost_deathlord": ("lich_king_30e_330s.pth", None),
    "husband_custom": ("husband_voice_50e_1000s.pth", "husband_voice.index"),
}


def download_all(repo: str, tag: str) -> None:
    gh = shutil.which("gh")
    if not gh:
        raise RuntimeError("GitHub CLI `gh` is required to download release assets")
    DEST_ROOT.mkdir(parents=True, exist_ok=True)
    for slot_id, (pth_name, idx_name) in SLOT_ASSETS.items():
        slot_dir = DEST_ROOT / slot_id
        slot_dir.mkdir(parents=True, exist_ok=True)
        for fname in (pth_name, idx_name):
            if not fname:
                continue
            target = slot_dir / fname
            if target.is_file() and target.stat().st_size > 1024:
                print(f"[skip] {slot_id}/{fname} already present ({target.stat().st_size // 1024} KB)")
                continue
            print(f"[pull] {repo}@{tag} -> {slot_id}/{fname} ...")
            subprocess.run(
                [gh, "release", "download", tag, "-R", repo, "-p", fname, "-D", str(slot_dir), "--clobber"],
                check=True,
            )
    print(f"[done] All 9 RVC v2 base models synced under {DEST_ROOT}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="erantheee/khadas-voice-dock")
    ap.add_argument("--tag", default="rvc-models-v1")
    args = ap.parse_args()
    download_all(args.repo, args.tag)


if __name__ == "__main__":
    main()
