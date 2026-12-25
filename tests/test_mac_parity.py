from __future__ import annotations

import os
import numpy as np

from edge.coreaudio_duplex import MacAudioDevice, release_bluetooth_hfp_input, select_mac_io
from edge.dsp_pipeline import EdgeVoicePipeline
from edge.emotion_engine import (
    EmotionEngine,
    SileroVadGate,
    compile_emotional_plan,
    shape_slot_laugh_clip,
)
from edge.rvc_mac_worker import MacOnnxRvcWorker
from edge.session_memory import (
    apply_manual_event,
    compute_wound_voice_targets,
    record_turn_fast,
    reset_session,
)


def test_mac_io_pinning_prefers_shure_blocks_blackhole_input_and_avoids_airpods_hfp():
    inputs = [
        MacAudioDevice(index=0, name="BlackHole 2ch", max_in=2, max_out=2, default_sr=48000.0, is_default_in=True),
        MacAudioDevice(index=1, name="Eran's AirPods Pro", max_in=1, max_out=2, default_sr=48000.0),
        MacAudioDevice(index=2, name="MacBook Air麦克风", max_in=1, max_out=0, default_sr=48000.0),
        MacAudioDevice(index=3, name="Shure MV7+", max_in=1, max_out=2, default_sr=48000.0),
        MacAudioDevice(index=4, name="“Eran‘s HUAWEI Mate XT”的麦克风", max_in=1, max_out=0, default_sr=48000.0),
    ]
    outputs = [
        MacAudioDevice(index=0, name="BlackHole 2ch", max_in=2, max_out=2, default_sr=48000.0),
        MacAudioDevice(index=1, name="Eran's AirPods Pro", max_in=1, max_out=2, default_sr=48000.0, is_default_out=True),
        MacAudioDevice(index=3, name="Shure MV7+", max_in=1, max_out=2, default_sr=48000.0),
        MacAudioDevice(index=5, name="MacBook Air扬声器", max_in=0, max_out=2, default_sr=48000.0),
    ]
    mic, mon, virt = select_mac_io(inputs, outputs, mic_source="auto")
    assert mic is not None and mic.name == "Shure MV7+"
    assert mon is not None and mon.name == "Eran's AirPods Pro"
    assert virt is not None and virt.name == "BlackHole 2ch"

    # Without Shure MV7+, auto mode picks built-in MacBook mic rather than AirPods mic (preserving 48kHz A2DP output)
    inputs_no_usb = [d for d in inputs if "Shure" not in d.name]
    mic2, mon2, virt2 = select_mac_io(inputs_no_usb, outputs, mic_source="auto")
    assert mic2 is not None and mic2.name == "MacBook Air麦克风"
    assert mon2 is not None and mon2.name == "Eran's AirPods Pro"
    assert virt2 is not None and virt2.name == "BlackHole 2ch"


def test_deadpan_keyword_compiler_tiers_and_verbatim_mixed_dialogue():
    # Pure "哈哈哈" across Tiers 1, 2, 3
    p_l1 = compile_emotional_plan("哈哈哈", slider_pct=20)
    p_l2 = compile_emotional_plan("哈哈哈哈", slider_pct=55)
    p_l3 = compile_emotional_plan("哈哈哈哈哈", slider_pct=90, session_overlay={"is_low_san": True})
    assert p_l1.is_pure_keyword and p_l1.keyword_kind == "laugh" and p_l1.tier == 1
    assert p_l2.is_pure_keyword and p_l2.keyword_kind == "laugh" and p_l2.tier == 2
    assert p_l3.is_pure_keyword and p_l3.keyword_kind == "laugh" and p_l3.tier == 3
    assert p_l3.emotion == "fearful"  # Low-SAN unhinged dark laugh
    assert p_l1.vol < p_l2.vol < p_l3.vol

    # Pure "呜呜呜" and "嘤嘤嘤"
    p_cry = compile_emotional_plan("呜呜呜", slider_pct=82)
    p_whimp = compile_emotional_plan("嘤嘤嘤", slider_pct=25)
    assert p_cry.is_pure_keyword and p_cry.keyword_kind == "cry" and p_cry.tier == 3 and p_cry.emotion == "sad"
    assert p_whimp.is_pure_keyword and p_whimp.keyword_kind == "whimper" and p_whimp.tier == 1

    # Mixed keyword + dialogue must strip literal deadpan keyword while preserving content words & numbers 100% verbatim
    p_mix_cry = compile_emotional_plan("呜呜呜你别过来我只剩3滴血了", slider_pct=78)
    assert not p_mix_cry.is_pure_keyword
    assert p_mix_cry.keyword_kind == "cry"
    assert "呜呜呜" not in p_mix_cry.spoken_text
    assert "你别过来我只剩3滴血了" in p_mix_cry.spoken_text

    p_mix_laugh = compile_emotional_plan("哈哈哈这也太离谱了吧100点大失败", slider_pct=65)
    assert not p_mix_laugh.is_pure_keyword
    assert p_mix_laugh.keyword_kind == "laugh"
    assert "哈哈哈" not in p_mix_laugh.spoken_text
    assert "这也太离谱了吧100点大失败" in p_mix_laugh.spoken_text


def test_emotion_mode_mutes_live_passthrough_and_runs_full_asr_to_tts_plus_no_custom_85st_leak(monkeypatch):
    sr = 48000
    pipe = EdgeVoicePipeline(sample_rate=sr)
    captured = []
    pipe.on_emotion_utterance = lambda utt, s: captured.append((len(utt), s))

    t = np.arange(480, dtype=np.float32) / sr
    speech_blk = (0.18 * np.sin(2.0 * np.pi * 195.0 * t)).astype(np.float32)
    silence_blk = np.zeros(480, dtype=np.float32)

    # 1. "没情感" (emotion_enabled=False): live voice filter plays immediately (can talk & sing!), no ASR/TTS capture
    pipe.set_emotion_mode(False)
    for _ in range(40):
        out_off = pipe.process_block(speech_blk)
    for _ in range(36):
        _ = pipe.process_block(silence_blk)
    assert float(np.sqrt(np.mean(out_off ** 2))) > 0.02
    assert len(captured) == 0

    # 2. "有情感" (emotion_enabled=True): live mic-to-ear passthrough MUST be muted (zero weird low/-8.5st voice leak!)
    # while capturing the spoken phrase for full 8766 ASR -> Emotion Acting -> TTS!
    pipe.set_emotion_mode(True)
    live_rms = []
    for _ in range(40):
        out_on = pipe.process_block(speech_blk)
        live_rms.append(float(np.sqrt(np.mean(out_on ** 2))))
    assert max(live_rms) == 0.0, "Live DSP/filter passthrough MUST be silent when Emotion ASR->TTS mode is ON!"
    for _ in range(36):
        _ = pipe.process_block(silence_blk)
    assert len(captured) == 1

    # 3. `custom_forged` in "没情感" with a mounted ElevenLabs voice_id must ALSO mute local DSP (zero -8.5st filter leak!)
    pipe.set_emotion_mode(False)
    pipe.slots["custom_forged"].elevenlabs_voice_id = "test_el_vid"
    pipe.slots["custom_forged"].pitch_semitones = 0.0
    pipe.active_slot_id = "custom_forged"
    sts_captured = []
    pipe.on_sts_utterance = lambda utt, vid: sts_captured.append((len(utt), vid))
    for _ in range(52):
        out_custom = pipe.process_block(speech_blk)
        assert float(np.max(np.abs(out_custom))) == 0.0, "Mounted custom_forged must never leak local -8.5st DSP audio!"
    for _ in range(36):
        _ = pipe.process_block(silence_blk)
    assert len(sts_captured) == 1 and sts_captured[0][1] == "test_el_vid"

    # 4. Verify EmotionEngine runs full ASR -> Emotion -> TTS on BOTH normal dialogue AND keywords ("哈哈哈")
    import edge.emotion_engine as ee

    tts_calls = []
    monkeypatch.setattr(ee, "SileroVadGate", lambda *a, **kw: type("V", (), {"analyze_16k": lambda self, x: (True, 0.9, 400)})())
    monkeypatch.setattr(
        ee,
        "synthesize_minimax_pcm_48k",
        lambda spoken_text, **kw: (tts_calls.append(spoken_text) or np.ones(12000, dtype=np.float32) * 0.25),
    )

    eng = EmotionEngine()
    pipe.active_slot_id = "girl_young"
    slot = pipe.active_slot
    slot.laugh_clips["belly_laugh"] = np.full(24000, -0.777, dtype=np.float32)

    monkeypatch.setattr(ee, "transcribe_utterance_16k", lambda pcm: ("别过来，门后面有怪物！", "fearful"))
    out_norm, plan_norm = eng.process_utterance_48k(np.ones(24000, dtype=np.float32) * 0.12, 85, slot, set(), keyword_only=False)
    assert out_norm is not None and len(out_norm) == 12000
    assert plan_norm is not None and plan_norm.emotion == "fearful"
    assert len(tts_calls) == 1

    monkeypatch.setattr(ee, "transcribe_utterance_16k", lambda pcm: ("哈哈哈哈", "happy"))
    out_kw, plan_kw = eng.process_utterance_48k(np.ones(24000, dtype=np.float32) * 0.12, 85, slot, set(), keyword_only=False)
    assert out_kw is not None and len(out_kw) == 12000
    assert len(tts_calls) == 2


def test_session_memory_wound_voice_extraction_and_click_free_glide():
    reset_session("test_trpg")
    snap, changed = record_turn_fast("test_trpg", "糟糕，SC失败掉了8点SAN，而且刚才被抓伤受了6点血！")
    assert changed is True
    assert snap["san"]["current"] == 62
    assert snap["hp"]["current"] == 4
    wt = compute_wound_voice_targets("test_trpg")
    assert wt["pitch_delta_st"] < -0.10
    assert wt["tremor_boost"] > 0.08

    # Verify sudden wound target update glides smoothly without frame-boundary click
    sr = 48000
    pipe = EdgeVoicePipeline(sample_rate=sr)
    t = np.arange(480, dtype=np.float32) / sr
    blk = (0.2 * np.sin(2.0 * np.pi * 190.0 * t)).astype(np.float32)
    prev = pipe.process_block(blk)
    pipe.set_wound_targets(wt["pitch_delta_st"], wt["tremor_boost"], wt["reverb_boost"])
    nxt = pipe.process_block(blk)
    boundary_jump = abs(float(nxt[0]) - float(prev[-1]))
    assert boundary_jump < 0.30

    # Reset wipes ephemeral session cleanly
    wiped = reset_session("test_trpg")
    assert wiped["hp"]["current"] == 10 and wiped["san"]["current"] == 70 and wiped["conditions"] == []


def test_silero_vad_and_shaped_laugh_tiers():
    vad = SileroVadGate()
    silence_16k = np.zeros(16000, dtype=np.float32)
    has_sp, prob, _ = vad.analyze_16k(silence_16k)
    assert has_sp is False and prob == 0.0

    raw_laugh = (0.5 * np.sin(2.0 * np.pi * 220.0 * np.linspace(0, 1.8, 48000 * 2, dtype=np.float32))).astype(np.float32)
    c1 = shape_slot_laugh_clip(raw_laugh, tier=1, effective_slider=20)
    c3 = shape_slot_laugh_clip(raw_laugh, tier=3, effective_slider=95, is_low_san=True)
    assert len(c1) < len(c3)
    assert float(np.sqrt(np.mean(c1 ** 2))) < float(np.sqrt(np.mean(c3 ** 2)))


def test_mac_onnx_rvc_worker_streaming_and_utterance_conversion():
    if not (os.path.exists("models/contentvec_int8.onnx") and os.path.exists("models/goblin_32k_16.onnx")):
        return
    slots = {"goblin": ("models/goblin_32k_16.onnx", 32000)}
    if os.path.exists("models/husband_npu16.onnx"):
        slots["husband_custom"] = ("models/husband_npu16.onnx", 48000)

    worker = MacOnnxRvcWorker(
        "models/contentvec_int8.onnx",
        "models/swift.onnx",
        slot_models=slots,
        hop_ms=120,
    )
    try:
        assert worker.has_slot("goblin")
        sr = 48000
        t = np.linspace(0, 0.8, int(sr * 0.8), endpoint=False, dtype=np.float32)
        test_utt = (0.28 * np.sin(2.0 * np.pi * 195.0 * t) + 0.10 * np.sin(2.0 * np.pi * 390.0 * t)).astype(np.float32)

        # 1. Test full-phrase timbre lock conversion (goblin static-16 & husband dynamic/static)
        conv_gob = worker.convert_utterance_48k(test_utt, slot_id="goblin", pitch_shift_st=4.0)
        assert len(conv_gob) == len(test_utt) and np.isfinite(conv_gob).all()
        assert float(np.max(np.abs(conv_gob))) > 0.01

        if worker.has_slot("husband_custom"):
            conv_hus = worker.convert_utterance_48k(test_utt, slot_id="husband_custom", pitch_shift_st=0.0)
            assert len(conv_hus) == len(test_utt) and np.isfinite(conv_hus).all()
            assert float(np.max(np.abs(conv_hus))) > 0.01

        # 2. Test real-time 10ms block streaming push_and_pull at 10ms cadence
        outs = []
        import time
        for off in range(0, len(test_utt), 480):
            outs.append(worker.push_and_pull(test_utt[off : off + 480], pitch_shift_st=4.0, slot_id="goblin"))
            time.sleep(0.008)
        streamed = np.concatenate(outs)
        assert np.isfinite(streamed).all()
        assert float(np.max(np.abs(streamed))) > 0.01
    finally:
        worker.close()


def test_cross_mic_rvc_pitch_invariance_and_bluetooth_hfp_release(monkeypatch):
    import edge.coreaudio_duplex as cad

    switched = []
    monkeypatch.setattr(cad, "set_macos_default_input", lambda name: (switched.append(name) or True))

    inputs = [
        MacAudioDevice(index=1, name="Eran的AirPods Pro", max_in=1, max_out=2, default_sr=24000.0, is_default_in=True),
        MacAudioDevice(index=2, name="MacBook Air麦克风", max_in=1, max_out=0, default_sr=48000.0),
        MacAudioDevice(index=3, name="“Eran‘s HUAWEI Mate XT”的麦克风", max_in=1, max_out=0, default_sr=48000.0),
    ]
    released = release_bluetooth_hfp_input(inputs, current_sys_in="Eran的AirPods Pro")
    assert released == "MacBook Air麦克风"
    assert switched == ["MacBook Air麦克风"]

    # Must NEVER touch system input if user explicitly set BlackHole 2ch for WeChat/Discord
    switched.clear()
    assert release_bluetooth_hfp_input(inputs, current_sys_in="BlackHole 2ch") == ""
    assert switched == []

    # Verify RVC semitone transposition is 100% invariant even if a wireless mic misdetects female F0 as 159Hz
    pipe = EdgeVoicePipeline(sample_rate=48000)
    pipe.neural_slots = {"husband_custom", "frost_deathlord", "man_elder", "goblin"}
    pipe.set_speaker_profile("female")

    # Simulate clean Mac mic (212 Hz) vs compressed wireless mic (159 Hz)
    pipe.speaker_f0_hz = 212.0
    pipe._speaker_base_frames.extend([212.0] * 30)
    keys_mac_mic = {sid: pipe.compute_neural_rvc_key(sid) for sid in ("husband_custom", "frost_deathlord", "man_elder", "goblin")}

    pipe.speaker_f0_hz = 159.4
    pipe._speaker_base_frames.clear()
    pipe._speaker_base_frames.extend([159.4] * 80)
    keys_wireless_mic = {sid: pipe.compute_neural_rvc_key(sid) for sid in ("husband_custom", "frost_deathlord", "man_elder", "goblin")}

    assert keys_mac_mic == keys_wireless_mic
    assert keys_mac_mic["husband_custom"] == -10
    assert keys_mac_mic["frost_deathlord"] == -10
    assert keys_mac_mic["man_elder"] == -8
    assert keys_mac_mic["goblin"] == 10  # female bank goblin (+10st pure pitch shift; male bank = +7st)


def test_rnnoise_vad_gate_blocks_ambient_noise_from_rvc_hallucinations():
    sr = 48000
    vc_inputs = []

    def _spy_vc(audio_48k, slot, _emo, _shift_st, _formant):
        vc_inputs.append(audio_48k.copy())
        return audio_48k

    pipe = EdgeVoicePipeline(sample_rate=sr, vc_fn=_spy_vc)
    pipe.neural_slots = {"husband_custom"}
    pipe.active_slot_id = "husband_custom"
    pipe.set_denoise_enabled(True)

    # Feed 400ms of broadband room/mic noise (in_rms ~0.008): RVC input MUST remain strictly gated to 0.0
    rng = np.random.default_rng(123)
    noise = rng.normal(0.0, 0.008, size=480 * 40).astype(np.float32)
    for k in range(40):
        _ = pipe.process_block(noise[k * 480 : (k + 1) * 480])
    steady_noise_rms = max(float(np.sqrt(np.mean(b ** 2))) for b in vc_inputs[5:])
    assert steady_noise_rms == 0.0, f"Ambient noise leaked into RVC ({steady_noise_rms}), risking ContentVec hallucinations!"

    # Feed voiced harmonic speech + noise: gate MUST open cleanly
    vc_inputs.clear()
    t = np.arange(480 * 25, dtype=np.float32) / sr
    speech = (0.16 * np.sin(2.0 * np.pi * 210.0 * t) + 0.08 * np.sin(2.0 * np.pi * 420.0 * t)).astype(np.float32)
    for k in range(25):
        _ = pipe.process_block(speech[k * 480 : (k + 1) * 480])
    voiced_rms = max(float(np.sqrt(np.mean(b ** 2))) for b in vc_inputs[5:])
    assert voiced_rms > 0.05
