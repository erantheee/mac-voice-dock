from __future__ import annotations

import numpy as np

from cloud.elevenlabs_client import (
    build_elevenlabs_acoustic_prompt,
    float32_to_wav_bytes,
    preshift_reference_wav,
    wav_bytes_to_float32,
)
from edge.audio_devices import parse_alsa_list, select_io_pair
from edge.dsp_pipeline import EdgeVoicePipeline, estimate_f0_yin
from edge.server import DockStateController


def test_controller_initializes_with_same_gender_age_tiers():
    ctrl = DockStateController(start_audio=False)
    snap = ctrl.snapshot()
    assert snap["ic_mode"] is True
    assert snap["gender_bank"] == "female"
    slot_ids = [s["slot_id"] for s in snap["slots"]]
    # 3 female age tiers + 3 shared character/custom slots = 6 visible slots (husband_custom & frost_deathlord are male-only)
    assert slot_ids == [
        "girl_young",
        "woman_middle",
        "woman_elder",
        "goblin",
        "pop_harmony",
        "custom_forged",
    ]

    # Switch to male bank even from a shared slot (like pop_harmony) and verify active_slot switches immediately
    ctrl.pipeline.active_slot_id = "pop_harmony"
    ctrl.pipeline.set_gender_bank("male")
    snap_male = ctrl.snapshot()
    male_ids = [s["slot_id"] for s in snap_male["slots"]]
    assert male_ids[:4] == ["man_young", "man_middle", "man_elder", "frost_deathlord"]
    assert "husband_custom" in male_ids
    assert snap_male["active_slot"] == "man_young"


def test_yin_f0_never_octave_doubles_female_voice_with_strong_harmonics():
    sr = 12000
    t = np.arange(512, dtype=np.float32) / sr
    # Fundamental 193 Hz female voice with stronger 2nd harmonic (386 Hz) + 3rd harmonic (579 Hz)
    sig = (0.35 * np.sin(2 * np.pi * 193.0 * t)
           + 0.75 * np.sin(2 * np.pi * 386.0 * t)
           + 0.40 * np.sin(2 * np.pi * 579.0 * t)).astype(np.float32)
    f0 = estimate_f0_yin(sig, sr=sr, fmin=80.0, fmax=340.0)
    assert 186.0 <= f0 <= 200.0, f"Expected ~193Hz fundamental, got {f0}Hz"


def test_goblin_always_shifts_up_and_applies_rasp():
    sr = 48000
    pipe = EdgeVoicePipeline(sample_rate=sr)
    pipe.active_slot_id = "goblin"
    t = np.arange(480, dtype=np.float32) / sr
    frame = (0.22 * np.sin(2 * np.pi * 195.0 * t)).astype(np.float32)
    for _ in range(6):
        out = pipe.process_block(frame)
    assert pipe.applied_shift_st > 4.0, f"Goblin must shift pitch UP, got {pipe.applied_shift_st}st"
    assert out.shape == frame.shape and np.isfinite(out).all()


def test_elevenlabs_8766_prompt_builder_locks_gender_and_expands_short_cn():
    male_prompt = build_elevenlabs_acoustic_prompt("低沉磁性大叔", target_gender="male", env_path="/nonexistent")
    assert "Strictly MALE voice" in male_prompt
    assert len(male_prompt) >= 100

    female_prompt = build_elevenlabs_acoustic_prompt("少女", target_gender="female", env_path="/nonexistent")
    assert "Strictly FEMALE voice" in female_prompt
    assert len(female_prompt) >= 100

    # Verify cross-gender voiceprint preshift (-4.5st) runs cleanly on 16kHz WAV
    t = np.linspace(0, 1.0, 16000, endpoint=False, dtype=np.float32)
    wav_in = float32_to_wav_bytes(0.3 * np.sin(2 * np.pi * 210.0 * t), sample_rate=16000)
    wav_shifted = preshift_reference_wav(wav_in, preshift_semitones=-4.5)
    pcm_out, sr_out = wav_bytes_to_float32(wav_shifted)
    assert sr_out == 16000 and len(pcm_out) > 8000


def test_alsa_pinning_blocks_usbc_headset_mic_and_picks_dedicated_mic():
    arecord_txt = """
**** List of CAPTURE Hardware Devices ****
card 2: rockchipsoundmi [rockchip,sound-micarray], device 0: fe4b0000.pdm-dummy_codec dummy_codec-0 [pdm]
card 3: USBCHeadset [USB-C Headset], device 0: USB Audio [USB Audio]
card 4: Q2U [Samson Q2U Microphone], device 0: USB Audio [USB Audio]
"""
    aplay_txt = """
**** List of PLAYBACK Hardware Devices ****
card 0: rockchipdp0 [rockchip-dp0], device 0: spdif [spdif]
card 1: rockchiphdmi0 [rockchip-hdmi0], device 0: hdmi [hdmi]
card 3: USBCHeadset [USB-C Headset], device 0: USB Audio [USB Audio]
card 4: Q2U [Samson Q2U Microphone], device 0: USB Audio [USB Audio]
"""
    caps = parse_alsa_list(arecord_txt, "capture")
    plays = parse_alsa_list(aplay_txt, "playback")
    mic, hp = select_io_pair(caps, plays)
    assert hp is not None and hp.card == 3
    assert mic is not None and mic.card == 4


def test_alsa_pinning_falls_back_to_onboard_pdm_mic_when_only_usbc_headset_plugged():
    arecord_txt = """
card 2: rockchipsoundmi [rockchip,sound-micarray], device 0: fe4b0000.pdm-dummy_codec dummy_codec-0 [pdm]
card 3: USBCHeadset [USB-C Headset], device 0: USB Audio [USB Audio]
"""
    aplay_txt = """
card 1: rockchiphdmi0 [rockchip-hdmi0], device 0: hdmi [hdmi]
card 3: USBCHeadset [USB-C Headset], device 0: USB Audio [USB Audio]
"""
    mic, hp = select_io_pair(parse_alsa_list(arecord_txt, "capture"), parse_alsa_list(aplay_txt, "playback"))
    assert hp is not None and hp.card == 3
    assert mic is not None and mic.card == 2


def test_ic_ooc_crossfade_and_laugh_ducking_and_bbox_transient():
    sr = 48000
    pipe = EdgeVoicePipeline(sample_rate=sr)
    t = np.linspace(0, 0.1, int(sr * 0.1), endpoint=False, dtype=np.float32)
    laugh_clip = 0.6 * np.sin(2 * np.pi * 240.0 * t)
    pipe.active_slot.laugh_clips["belly_laugh"] = laugh_clip

    frame = (0.25 * np.sin(2 * np.pi * 190.0 * np.linspace(0, 0.02, 960, endpoint=False))).astype(np.float32)
    out_ic = pipe.process_block(frame)
    assert out_ic.shape == frame.shape
    assert np.isfinite(out_ic).all()

    pipe.set_ic_mode(False)
    out_ooc = pipe.process_block(frame)
    assert out_ooc.shape == frame.shape
    assert np.max(np.abs(np.diff(out_ooc))) < 0.25

    pipe.set_ic_mode(True)
    _ = pipe.process_block(frame)
    assert pipe.trigger_paralinguistic_laugh(0.95) is True
    out_laugh = pipe.process_block(frame * 0.05)
    assert float(np.sqrt(np.mean(out_laugh ** 2))) > 0.10
