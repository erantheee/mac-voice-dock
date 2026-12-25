"""Lightweight on-board HTTP Touch Console & ElevenLabs Voice Designer for Khadas Edge2.

Serves BOTH:
1. Smartphone Fullscreen Companion UI (over 5G hotspot / USB tethering)
2. On-board MIPI/HDMI Touchscreen Kiosk (`chromium --kiosk http://127.0.0.1:8080`)
"""

from __future__ import annotations

import argparse
import sys
import base64
import json
import os
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent

from cloud.elevenlabs_client import (
    clone_voice_ivc,
    design_voice_previews,
    float32_to_wav_bytes,
    list_elevenlabs_voices,
    save_designed_voice,
    stream_sts_pcm_48k,
    synthesize_calibration_profile,
    synthesize_laugh_pcm,
)
from edge.alsa_duplex import AlsaDuplexRunner
from edge.audio_devices import list_alsa_devices, select_io_pair
from edge.coreaudio_duplex import (
    CoreAudioDuplexRunner,
    get_macos_default_input_name,
    get_macos_default_output_name,
    list_mac_devices,
    list_macos_input_names,
    list_macos_output_names,
    reconnect_paired_phone_bluetooth,
    reinit_portaudio_devices,
    release_bluetooth_hfp_input,
    select_mac_io,
    set_macos_default_input,
)
from edge.dsp_pipeline import EdgeVoicePipeline, VoiceSlot
from edge.emotion_engine import EmotionEngine, compile_emotional_plan
from edge.session_memory import (
    apply_manual_event,
    compute_wound_voice_targets,
    get_session_snapshot,
    record_turn_fast,
    reset_session,
)


TOUCH_UI_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,user-scalable=no"/>
<meta name="apple-mobile-web-app-capable" content="yes"/>
<title>Khadas AI Voice Dock · CES</title>
<style>
  :root { --bg:#0b0f17; --card:#151c2c; --card2:#0f172a; --ic:#38bdf8; --ooc:#64748b; --acc:#a855f7; --txt:#f1f5f9; --mut:#94a3b8; }
  * { box-sizing:border-box; user-select:none; -webkit-tap-highlight-color:transparent; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif; background:var(--bg); color:var(--txt); padding:12px; max-width:760px; margin-inline:auto; }
  .banner { display:flex; justify-content:space-between; align-items:center; padding:11px 14px; border-radius:14px; margin-bottom:10px; border:2px solid var(--ic); background:var(--card2); gap:10px; }
  .banner.ooc { border-color:var(--ooc); opacity:0.85; }
  .top-row { display:flex; gap:8px; margin-bottom:12px; }
  .icooc-btn { width:100%; padding:18px 14px; border:none; border-radius:14px; font-size:19px; font-weight:800; cursor:pointer; color:#081018; background:var(--ic); }
  .icooc-btn.ooc { background:#475569; color:#f8fafc; }
  .emo-sel { background:#ea580c !important; border-color:#fdba74 !important; box-shadow:0 0 0 2px rgba(251,146,60,0.4); }
  .panel { background:var(--card); border-radius:14px; padding:13px; margin-bottom:12px; }
  .grid { display:grid; grid-template-columns:1fr 1fr; gap:9px; margin-bottom:12px; }
  .slot { padding:14px 12px; border-radius:13px; background:var(--card); border:2px solid #1e293b; color:var(--txt); font-size:14.5px; font-weight:700; text-align:left; cursor:pointer; display:flex; flex-direction:column; gap:4px; }
  .slot small { font-size:11.5px; color:var(--mut); font-weight:500; }
  .slot.active { border-color:var(--acc); background:#1e1b4b; }
  input, select, textarea, button { font-size:14px; font-family:inherit; }
  .ctrl-in { width:100%; padding:10px; border-radius:10px; border:1px solid #334155; background:#090d16; color:#fff; margin:6px 0; user-select:text; }
  .row { display:flex; gap:8px; flex-wrap:wrap; align-items:center; }
  .act { flex:1; padding:10px 12px; border-radius:10px; border:1px solid transparent; font-weight:700; background:#334155; color:#fff; cursor:pointer; min-width:110px; }
  .act.pri { background:var(--acc); }
  .act.sel { background:#0284c7; border-color:#38bdf8; box-shadow:0 0 0 2px rgba(56,189,248,0.35); }
  .act.gender-sel { background:#7c3aed; border-color:#e9d5ff; box-shadow:0 0 0 2px rgba(192,132,252,0.45); }
  .chip { padding:6px 10px; border-radius:99px; border:1px solid #334155; background:#0f172a; color:#cbd5e1; font-size:12.5px; cursor:pointer; }
  .chip:hover { border-color:#a855f7; color:#fff; }
  .meta { font-size:12px; color:var(--mut); margin-top:6px; line-height:1.45; }
  .subbox { background:var(--card2); border:1px solid #1e293b; border-radius:10px; padding:10px; margin-top:8px; }
  .emo-panel { border:1px solid #f97316; background:linear-gradient(180deg,#181826 0%,#151c2c 100%); }
  .vit-bar { flex:1; background:#090d16; border:1px solid #1e293b; border-radius:10px; padding:8px 10px; min-width:140px; }
  .badge { display:inline-block; padding:2px 8px; border-radius:99px; font-size:11.5px; font-weight:700; background:#1e293b; color:#cbd5e1; margin-right:4px; }
  .badge.warn { background:#7f1d1d; color:#fecaca; }
  .badge.ok { background:#064e3b; color:#a7f3d0; }
</style>
</head>
<body>
  <div id="banner" class="banner">
    <div>
      <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
        <span id="platBadge" class="badge">Voice Dock</span>
        <strong id="modeLabel">IC · 角色入戏态</strong>
      </div>
      <div id="ioInfo" class="meta" style="margin-top:3px;">检测音频接口中...</div>
      <div id="errInfo" class="meta" style="margin-top:2px;color:#fca5a5;display:none;"></div>
    </div>
    <div id="activeName" style="font-weight:800;color:#38bdf8;text-align:right;">少女 · 青年女孩</div>
  </div>

  <div class="top-row">
    <button id="icBtn" class="icooc-btn" onclick="toggleIc()">⚔️ 一键切 OOC 原声 (当前: IC 入戏)</button>
  </div>

  <!-- macOS Dedicated CoreAudio + Virtual Mic Routing Panel -->
  <div id="macAudioPanel" class="panel" style="display:none;border:1px solid #0284c7;">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px;">
      <span style="font-weight:800;">🍎 Mac 音频与全局虚拟麦路由</span>
      <span id="sysMicBadge" class="badge">系统默认输入: 检测中</span>
    </div>
    <div class="row" style="margin-top:8px;">
      <div style="flex:1;min-width:210px;">
        <div class="meta" style="margin:0 0 3px;display:flex;justify-content:space-between;align-items:center;">
          <span>🎤 物理输入麦（支持手机麦 / USB麦 / 内置麦）</span>
          <button id="rescanPhoneBtn" type="button" class="chip" style="padding:2px 8px;font-size:11.5px;border-color:#38bdf8;color:#7dd3fc;" onclick="rescanPhoneMic()">📱 重连手机麦/刷新</button>
        </div>
        <select id="macInSel" class="ctrl-in" style="margin:0;" onchange="applyMacRouting()"></select>
      </div>
      <div style="flex:1;min-width:210px;">
        <div class="meta" style="margin:0 0 3px;">🎧 监听输出（纯软件音量，绝不改系统外放音量）</div>
        <select id="macOutSel" class="ctrl-in" style="margin:0;" onchange="applyMacRouting()"></select>
      </div>
    </div>
    <div class="row" style="margin-top:8px;">
      <button id="monToggleBtn" type="button" class="act sel" onclick="toggleMacMonitor()">🎧 耳返监听: 开启</button>
      <button id="virtToggleBtn" type="button" class="act sel" onclick="toggleMacVirtual()">📡 BlackHole 虚拟麦: 开启</button>
      <button id="sysHijackBtn" type="button" class="act pri" onclick="toggleSystemBlackHole()">⚡ 一键切微信/系统输入到 BlackHole</button>
    </div>
    <div class="row" style="margin-top:8px;">
      <button id="recAuditionBtn" type="button" class="act" style="background:#0f766e;border-color:#2dd4bf;" onclick="runCleanAudition(false)">🎙️ 录 4 秒纯净试听回放（外放不串本人原声）</button>
      <button id="replayAuditionBtn" type="button" class="act" style="background:#1e293b;" onclick="runCleanAudition(true)" disabled>🔁 用当前角色重听刚才那段话</button>
    </div>
    <div id="antiHowlNote" class="meta" style="color:#fcd34d;display:none;">
      ⚠️ 未接耳机（当前为内置麦 + 外放扬声器）：若开启实时外放，你嘴里的本人原声与扬声器变声会在空气中同时混在一起并被麦克风二次拾取！未戴耳机时已自动静音实时外放，请点上方【🎙️ 录 4 秒纯净试听回放】听 100% 纯净 Khadas 滤镜效果（戴上耳机后实时耳返自动开启；若仍想强制外放可 <a href="#" onclick="forceLiveSpeaker();return false;" style="color:#38bdf8;">点此开启</a>）。
    </div>
  </div>

  <div class="panel">
    <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
      <span style="font-weight:700;">🎧 安全监听软件音量: <span id="volLabel">55%</span></span>
      <span id="meterLabel" class="meta" style="margin:0;">IN: -100dB | OUT: -100dB</span>
    </div>
    <input id="volSlider" type="range" min="0" max="90" value="55" style="width:100%;margin-top:8px;" oninput="setVol(this.value)"/>
    <div id="alsaMicRow" class="row" style="margin-top:8px;">
      <button id="micOnboardBtn" class="act" onclick="setMicSrc('auto')">🎤 专用/板载麦</button>
      <button id="micHeadsetBtn" class="act" onclick="setMicSrc('headset')">🎧 临时用耳机麦</button>
    </div>
    <div style="margin-top:8px;font-size:12px;color:var(--mut);">本人声底锁定与独立降噪开关（降噪关闭时 100% 保留嗓音沙哑颗粒感；环境嘈杂时可单独开启降噪）</div>
    <div class="row" style="margin-top:5px;">
      <button id="spkFemaleBtn" type="button" class="act sel" onclick="setSpeakerProfile('female')">🗣️ 我是女声</button>
      <button id="spkMaleBtn" type="button" class="act" onclick="setSpeakerProfile('male')">🗣️ 我是男声</button>
      <button id="denoiseBtn" type="button" class="act" onclick="toggleDenoise()">🧼 实时降噪: 关闭</button>
    </div>
    <div style="margin-top:8px;font-size:12px;color:var(--mut);">目标角色分组</div>
    <div class="row" style="margin-top:5px;">
      <button id="bankFemaleBtn" type="button" class="act" onclick="setGenderBank('female')">👩 女声角色 (青/中/老年女)</button>
      <button id="bankMaleBtn" type="button" class="act" onclick="setGenderBank('male')">👨 男声角色 (青/中/老年男)</button>
    </div>
  </div>

  <!-- Two-Option Emotion Mode: 没情感 (Real-Time Filter/RVC/STS) vs 有情感 (Full 8766 ASR -> Emotion Acting -> TTS) -->
  <div class="panel emo-panel">
    <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
      <span style="font-weight:800;font-size:15.5px;">🎭 发声情感模式</span>
      <span id="emoModeBadge" class="badge ok">没情感 · 实时变声滤镜 (可唱歌)</span>
    </div>
    <div class="row" style="margin-top:9px;">
      <button id="emoOffBtn" type="button" class="act sel" onclick="setEmotionMode(false)">🎛️ 没情感（实时变声 / 可唱歌）</button>
      <button id="emoOnBtn" type="button" class="act" onclick="setEmotionMode(true)">🔥 有情感（全量 ASR → 情感演绎 TTS）</button>
    </div>
    <div id="emoStatus" class="meta" style="color:#fdba74;margin-top:7px;">
      当前为【没情感】：运行低延迟实时 RVC / 声音滤镜（正常说话与唱歌；自捏声线走原词真声 STS）。
    </div>
  </div>

  <!-- TRPG Wound Voice / SessionMemory Panel -->
  <div class="panel">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px;">
      <span style="font-weight:800;">🩸 跑团状态声学联动 (Wound Voice · 纯内存不落盘)</span>
      <span id="woundReadout" class="meta" style="margin:0;">状态平稳</span>
    </div>
    <div class="row" style="margin-top:8px;">
      <div class="vit-bar">
        <div style="font-size:12.5px;font-weight:700;color:#fca5a5;">❤️ HP: <span id="hpLbl">10 / 10</span></div>
      </div>
      <div class="vit-bar">
        <div style="font-size:12.5px;font-weight:700;color:#c4b5fd;">👁️ SAN: <span id="sanLbl">70 / 70</span></div>
      </div>
      <div id="condBox" style="flex:1;min-width:140px;"></div>
    </div>
    <div class="row" style="margin-top:8px;">
      <button type="button" class="chip" onclick="postSession({hp_delta:-3})">🩸 -3 HP 受伤</button>
      <button type="button" class="chip" onclick="postSession({san_delta:-6})">👁️ -6 SAN 动摇</button>
      <button type="button" class="chip" onclick="postSession({san_delta:-15,add_condition:'临时疯狂'})">🧠 -15 SAN 疯狂</button>
      <button type="button" class="chip" onclick="postSession({hp_delta:4})">🩹 +4 HP 急救</button>
      <button type="button" class="chip" style="border-color:#ef4444;color:#fecaca;" onclick="postSession({reset:true})">🧹 清空本局</button>
    </div>
    <div class="row" style="margin-top:6px;">
      <input id="kpNoteIn" class="ctrl-in" style="flex:1;margin:0;" placeholder="输入 KP 判定自动联动声线，例：SC失败掉8点SAN / 受了4点重伤"/>
      <button type="button" class="act" style="flex:0 0 auto;min-width:86px;" onclick="submitKpNote()">同步状态</button>
    </div>
  </div>

  <div id="slots" class="grid"></div>

  <!-- Custom Slot Runtime Status Bar (shown when custom voice has an ElevenLabs voice_id) -->
  <div id="customModeBar" class="panel" style="display:none;border:1px solid #7c3aed;">
    <div style="font-weight:700;">🎛️ 已挂载自捏真声：<span id="customVoiceBadge" style="color:#c084fc;"></span></div>
    <div id="stsHint" class="meta">已彻底停用端侧假移调滤镜（无原声/低沉声串音）：【没情感】走原词真声同传 STS，【有情感】走 ASR → 情绪演绎 → 自捏真声 TTS。</div>
  </div>

  <!-- 8766-Style ElevenLabs Voice Designer -->
  <div class="panel">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px;">
      <div style="font-weight:800;font-size:16px;">🎛️ ElevenLabs 捏声音工作台 (8766 同款性别锁定)</div>
      <span class="meta" style="margin:0;">ElevenLabs ttv_v3 / IVC / STS</span>
    </div>

    <div style="margin-top:10px;font-size:12.5px;color:var(--mut);font-weight:600;">① 目标音色性别（必选，明确告诉 ElevenLabs 你要捏什么性别）</div>
    <div class="row" style="margin-top:6px;">
      <button id="tgMale" type="button" class="act gender-sel" onclick="setTargetGender('male')">✓ 👨 我要男声</button>
      <button id="tgFemale" type="button" class="act" onclick="setTargetGender('female')">👩 我要女声</button>
      <button id="tgCreature" type="button" class="act" onclick="setTargetGender('creature')">👹 奇幻/非人怪物</button>
    </div>

    <div style="margin-top:10px;font-size:12.5px;color:var(--mut);font-weight:600;">② 捏声方式</div>
    <select id="forgeMode" class="ctrl-in" onchange="onForgeModeChange()">
      <option value="design">✨ 方式 A：纯提示词直接生成 3 组样本来选（无需录音，最快）</option>
      <option value="morph">🎙️ 方式 B：录我 12s 声纹 + 提示词融合变形（保留你语调 + 跨性别预移调）</option>
      <option value="library">🧬 方式 C：从账号已有 ElevenLabs 音色库选声 / 上传参考音频克隆</option>
    </select>

    <!-- Mode B: User Voiceprint Morph Options (from 8766) -->
    <div id="morphBox" class="subbox" style="display:none;">
      <div style="font-size:12.5px;color:var(--mut);">跨性别/音域声底预处理（先移调再送 ElevenLabs 融合，防止漏原声）：</div>
      <select id="preshiftSel" class="ctrl-in">
        <option value="auto">自动匹配（女捏男自动 -4.5 半音；同性别 0 半音；生物 +6 半音）</option>
        <option value="-4.5">女 → 男声底转换 (-4.5 半音，沉稳男声)</option>
        <option value="0">保持本人原声底 (0 半音，同性别角色)</option>
        <option value="4.5">男 → 女声底转换 (+4.5 半音，清亮女声)</option>
        <option value="6.0">地精 / 细嗓生物声底 (+6.0 半音)</option>
      </select>
      <div style="font-size:12.5px;color:var(--mut);margin-top:4px;">
        角色质感变形强度：<strong id="strengthLbl" style="color:#c084fc;">48%</strong>（越高越贴近提示词，越低越像本人）
      </div>
      <input id="strengthRange" type="range" min="20" max="80" step="4" value="48" style="width:100%;margin-top:4px;" oninput="document.getElementById('strengthLbl').textContent=this.value+'%'"/>
    </div>

    <!-- Mode C: Saved ElevenLabs Voices & Audio Upload IVC Clone -->
    <div id="libraryBox" class="subbox" style="display:none;">
      <div style="font-size:12.5px;color:var(--mut);margin-bottom:4px;">账号已有 ElevenLabs 自捏/克隆与精选音色：</div>
      <div class="row">
        <select id="savedVoicesSel" class="ctrl-in" style="flex:2;margin:0;"></select>
        <button class="act pri" style="flex:0 0 auto;" onclick="mountSavedVoice()">⚡ 一键挂载上板</button>
      </div>
      <div style="border-top:1px dashed #334155;margin-top:10px;padding-top:8px;">
        <div style="font-size:12.5px;color:var(--mut);margin-bottom:6px;">或直接上传参考音频（WAV/MP3/OGG，如地精/角色原声）克隆上板：</div>
        <div class="row">
          <input id="cloneName" class="ctrl-in" style="flex:1;margin:0;" placeholder="克隆音色名称，例：魔兽地精"/>
          <label class="act" style="flex:0 0 auto;text-align:center;position:relative;overflow:hidden;background:#0284c7;">
            📁 上传音频克隆
            <input type="file" accept="audio/*,.wav,.mp3,.ogg,.m4a" style="position:absolute;inset:0;opacity:0;cursor:pointer;" onchange="uploadCloneFile(event)"/>
          </label>
        </div>
      </div>
    </div>

    <!-- Modes A & B Prompt Controls -->
    <div id="promptSection">
      <div id="quickChips" class="row" style="margin-top:10px;gap:6px;"></div>
      <textarea id="prompt" class="ctrl-in" rows="2" placeholder="输入中文或英文描述，例如：低沉磁性的三十岁冷峻男猎魔人，说话沉稳干脆有胸腔共鸣"></textarea>
      <input id="previewText" class="ctrl-in" placeholder="试听台词（选填，留空使用默认中文跑团试听台词）"/>
      <div class="row" style="margin-top:6px;">
        <button id="forgeBtn" class="act pri" onclick="runElevenLabsForge()">✨ 用 ElevenLabs 生成 3 组声音样本</button>
      </div>
    </div>

    <div id="candidates" style="margin-top:10px;display:flex;flex-direction:column;gap:8px;"></div>
    <div id="statusMsg" class="meta">按目标声线选择角色，支持 &lt;20ms 实时说话与跟唱。</div>
  </div>

<script>
const UI_VER = "20261225-v15";
let _actionSeq = 0;
let _lastActionAt = 0;
let _pollBusy = false;
let state = { ic_mode: true, gender_bank: "female", speaker_profile: "female", denoise_enabled: false, active_slot: "girl_young", slots: [], custom_sts_enabled: false, custom_voice_id: "", emotion_enabled: false, emotion_slider: 0, has_audition_clip: false };
let _volDraggingUntil = 0;
let targetGender = "male";
let selectedStyleKey = "male_young";
let lastAutoPrompt = "";

const GENDER_CHIPS = {
  male: [
    ["male_young", "阳光清朗青年男", "清朗干净的二十二岁青年男声，阳光干脆，吐字清晰自然"],
    ["male_middle", "低沉磁性中年叔音", "低沉磁性的三十八岁成熟男人，胸腔共鸣浑厚，沉稳有压迫感"],
    ["male_elder", "苍老沙哑老者", "七十岁苍老睿智的老者男声，略带沙哑与岁月沧桑感，语速沉稳"],
    ["frost_deathlord", "冰冠巫妖王男声", "冰封王座亡灵统帅男声，极低沉威严沙哑，带有寒冰王者压迫感"]
  ],
  female: [
    ["female_young", "灵动元气青年女孩", "清脆灵动的二十岁青年女孩，声音明亮带笑意与自然呼吸感"],
    ["female_middle", "沉稳干练中年熟女", "冷静干练的三十六岁成熟女性，中低音温润磁性，说话果断利落"],
    ["female_elder", "慈祥沙哑老年女人", "七十岁饱经风霜的老年女人，嗓音干涩温暖带轻微老年颤音"]
  ],
  creature: [
    ["goblin", "尖利嘶哑狡猾地精", "魔兽风尖利嘶哑又狡猾的地精商人，掐嗓鼻音重，贪婪滑稽语速快"],
    ["frost_deathlord", "深渊亡灵领主", "深渊亡灵骑士领主，低沉沙哑喉音与金属胸腔回响"],
    ["pop_harmony", "华丽流行主唱", "极具穿透力的现代流行歌手声线，高音通透明亮富有感染力"]
  ]
};

function renderChips() {
  const box = document.getElementById("quickChips");
  box.innerHTML = "";
  const list = GENDER_CHIPS[targetGender] || GENDER_CHIPS.male;
  list.forEach(([skey, label, desc]) => {
    const b = document.createElement("button");
    b.className = "chip";
    b.textContent = label;
    b.onclick = () => {
      selectedStyleKey = skey;
      lastAutoPrompt = desc;
      document.getElementById("prompt").value = desc;
    };
    box.appendChild(b);
  });
}

function _genderTitle(g) {
  return g === "male" ? "男声" : (g === "female" ? "女声" : "奇幻生物");
}

function _updateForgeBtnLabel() {
  const m = document.getElementById("forgeMode").value;
  const gTxt = _genderTitle(targetGender);
  document.getElementById("forgeBtn").textContent = m === "morph"
    ? `🎙️ 录 12s 声纹并用 ElevenLabs 捏 3 组【${gTxt}】样本`
    : `✨ 用 ElevenLabs 直接捏 3 组【${gTxt}】样本`;
}

function setTargetGender(g, silent) {
  targetGender = g;
  const mBtn = document.getElementById("tgMale");
  const fBtn = document.getElementById("tgFemale");
  const cBtn = document.getElementById("tgCreature");
  mBtn.className = "act" + (g === "male" ? " gender-sel" : "");
  fBtn.className = "act" + (g === "female" ? " gender-sel" : "");
  cBtn.className = "act" + (g === "creature" ? " gender-sel" : "");
  mBtn.textContent = (g === "male" ? "✓ " : "") + "👨 我要男声";
  fBtn.textContent = (g === "female" ? "✓ " : "") + "👩 我要女声";
  cBtn.textContent = (g === "creature" ? "✓ " : "") + "👹 奇幻/非人怪物";

  const def = (GENDER_CHIPS[g] || [])[0];
  const pEl = document.getElementById("prompt");
  const curVal = pEl.value.trim();
  const isPresetPrompt = !curVal || curVal === lastAutoPrompt || Object.values(GENDER_CHIPS).some(arr => arr.some(item => item[2] === curVal));
  if (def && isPresetPrompt) {
    selectedStyleKey = def[0];
    lastAutoPrompt = def[2];
    pEl.value = def[2];
  }
  renderChips();
  _updateForgeBtnLabel();
  if (!silent) {
    document.getElementById("statusMsg").textContent = `已锁定捏声目标性别：【${_genderTitle(g)}】— 可选上方快捷标签或改描述，点击紫色按钮生成 3 组 ${_genderTitle(g)} 样本。`;
  }
}

async function onForgeModeChange() {
  const m = document.getElementById("forgeMode").value;
  document.getElementById("morphBox").style.display = m === "morph" ? "block" : "none";
  document.getElementById("libraryBox").style.display = m === "library" ? "block" : "none";
  document.getElementById("promptSection").style.display = m === "library" ? "none" : "block";
  _updateForgeBtnLabel();
  if (m === "library") {
    await loadSavedElevenVoices();
  }
}

async function loadSavedElevenVoices() {
  const sel = document.getElementById("savedVoicesSel");
  sel.innerHTML = "<option>正在读取 ElevenLabs 音色库...</option>";
  try {
    const r = await fetch("/api/forge/voices");
    const d = await r.json();
    sel.innerHTML = "";
    (d.voices || []).forEach(v => {
      const opt = document.createElement("option");
      const tag = (v.category === "generated" || v.category === "cloned") ? "★自捏/克隆" : "官方";
      opt.value = v.voice_id;
      opt.dataset.name = v.name;
      opt.textContent = `[${tag}] ${v.name}`;
      sel.appendChild(opt);
    });
  } catch (e) {
    sel.innerHTML = "<option>读取失败: " + e.message + "</option>";
  }
}

async function refresh(force) {
  if (_pollBusy && !force) return;
  if (!force && Date.now() - _lastActionAt < 900) return;
  _pollBusy = true;
  const seqAtStart = _actionSeq;
  try {
    const r = await fetch("/api/state", {cache: "no-store"});
    const next = await r.json();
    if (next.ui_version && next.ui_version !== UI_VER) {
      location.reload();
      return;
    }
    // Discard stale poll responses that finished AFTER a newer user click!
    if (!force && seqAtStart !== _actionSeq) return;
    state = next;
    render();
  } catch (_) {}
  finally {
    _pollBusy = false;
  }
}
function _markAction() {
  _actionSeq += 1;
  _lastActionAt = Date.now();
}

function render() {
  const b = document.getElementById("banner");
  const btn = document.getElementById("icBtn");
  b.className = state.ic_mode ? "banner" : "banner ooc";
  btn.className = state.ic_mode ? "icooc-btn" : "icooc-btn ooc";
  const isMac = state.platform === "darwin";
  const pb = document.getElementById("platBadge");
  pb.textContent = isMac ? "🍎 Mac 实时声音引擎" : "🎛️ Khadas Edge2";
  pb.className = "badge " + (state.audio_running ? "ok" : "warn");

  const emoOn = Boolean(state.emotion_enabled || (state.emotion_slider || 0) > 0);
  document.getElementById("modeLabel").textContent = state.ic_mode
    ? (emoOn ? "IC · 有情感 (ASR → 情绪演绎 TTS · 直通静音)" : (state.active_slot === "custom_forged" && state.custom_voice_id ? "IC · 自捏真声原词同传 STS" : "IC · 实时角色变声 (可唱歌)"))
    : "OOC · 玩家场外原声 (报骰/规则)";
  btn.textContent = state.ic_mode ? "⚔️ 一键切 OOC 原声 (当前: IC)" : "🎭 一键切回 IC 角色 (当前: OOC)";
  document.getElementById("ioInfo").textContent = `输入: ${state.input_dev} | 输出: ${state.output_dev} (${state.audio_running ? "LIVE" : "IDLE"})`;

  const errEl = document.getElementById("errInfo");
  if (state.audio_error) {
    errEl.style.display = "block";
    errEl.textContent = "音频提示: " + state.audio_error;
  } else {
    errEl.style.display = "none";
  }

  if (state.hw_volume_pct !== undefined && Date.now() > _volDraggingUntil) {
    document.getElementById("volLabel").textContent = state.hw_volume_pct + "%";
    document.getElementById("volSlider").value = state.hw_volume_pct;
  }

  // Mac CoreAudio Routing Panel
  document.getElementById("macAudioPanel").style.display = isMac ? "block" : "none";
  document.getElementById("alsaMicRow").style.display = isMac ? "none" : "flex";
  if (isMac && state.mac_audio) {
    const ma = state.mac_audio;
    const sysIn = ma.system_default_input || "未知";
    const isBhSys = sysIn.toLowerCase().includes("blackhole");
    const sb = document.getElementById("sysMicBadge");
    sb.textContent = `系统默认输入: ${sysIn}`;
    sb.className = "badge " + (isBhSys ? "ok" : "");

    const inSel = document.getElementById("macInSel");
    if (document.activeElement !== inSel) {
      inSel.innerHTML = "";
      inSel.add(new Option("⚡ 自动优选 (Shure MV7+ > 内置麦, 禁蓝牙麦)", "auto"));
      (ma.inputs || []).forEach(d => inSel.add(new Option(d.name, String(d.name))));
      inSel.value = ma.preferred_in || "auto";
    }
    const outSel = document.getElementById("macOutSel");
    if (document.activeElement !== outSel) {
      outSel.innerHTML = "";
      outSel.add(new Option("⚡ 自动跟随耳机/扬声器", ""));
      (ma.outputs || []).forEach(d => outSel.add(new Option(d.name, String(d.name))));
      outSel.value = ma.preferred_out || "";
    }

    const monBtn = document.getElementById("monToggleBtn");
    monBtn.className = "act" + (ma.monitor_enabled ? " sel" : "");
    monBtn.textContent = ma.monitor_enabled ? "🎧 耳返监听: 开启" : "🔇 耳返监听: 关闭";

    const virtBtn = document.getElementById("virtToggleBtn");
    virtBtn.className = "act" + (ma.virtual_enabled ? " sel" : "");
    virtBtn.textContent = ma.has_blackhole
      ? (ma.virtual_enabled ? "📡 BlackHole 虚拟麦: 开启" : "📡 BlackHole 虚拟麦: 关闭")
      : "⚠️ 未检测到 BlackHole 2ch";

    const hjBtn = document.getElementById("sysHijackBtn");
    hjBtn.textContent = isBhSys ? "↩️ 恢复原系统默认麦克风" : "⚡ 一键切微信/系统输入到 BlackHole";
    hjBtn.className = "act " + (isBhSys ? "sel" : "pri");

    document.getElementById("antiHowlNote").style.display = ma.anti_howl_active ? "block" : "none";
    const repBtn = document.getElementById("replayAuditionBtn");
    if (repBtn) repBtn.disabled = !state.has_audition_clip;
  }

  // Two-Option Emotion Mode & Status
  _renderEmoMode(emoOn);
  if (state.emotion_status) {
    document.getElementById("emoStatus").textContent = state.emotion_status;
  }

  // SessionMemory / Wound Voice Panel
  if (state.session) {
    const ss = state.session;
    document.getElementById("hpLbl").textContent = `${ss.hp.current} / ${ss.hp.max}`;
    document.getElementById("sanLbl").textContent = `${ss.san.current} / ${ss.san.max}`;
    const cb = document.getElementById("condBox");
    cb.innerHTML = (ss.conditions && ss.conditions.length)
      ? ss.conditions.map(c => `<span class="badge warn">${c}</span>`).join("")
      : `<span class="badge ok">无负面状态</span>`;
    const wt = ss.wound_targets || {};
    document.getElementById("woundReadout").textContent =
      `基调:${ss.baseline_emotion} | 音高偏移:${wt.pitch_delta_st || 0}st | 颤音:+${Math.round((wt.tremor_boost || 0)*100)}%`;
  }

  document.getElementById("micOnboardBtn").className = "act" + (state.mic_source === "auto" ? " sel" : "");
  document.getElementById("micHeadsetBtn").className = "act" + (state.mic_source === "headset" ? " sel" : "");
  const spkProf = state.speaker_profile || "female";
  const spkFBtn = document.getElementById("spkFemaleBtn");
  const spkMBtn = document.getElementById("spkMaleBtn");
  if (spkFBtn && spkMBtn) {
    spkFBtn.className = "act" + (spkProf === "female" ? " sel" : "");
    spkMBtn.className = "act" + (spkProf === "male" ? " sel" : "");
    spkFBtn.textContent = (spkProf === "female" ? "✓ " : "") + "🗣️ 我是女声";
    spkMBtn.textContent = (spkProf === "male" ? "✓ " : "") + "🗣️ 我是男声";
  }
  const dnOn = Boolean(state.denoise_enabled);
  const dnBtn = document.getElementById("denoiseBtn");
  if (dnBtn) {
    dnBtn.className = "act" + (dnOn ? " sel" : "");
    dnBtn.textContent = dnOn ? "🧼 实时降噪: 开启" : "🧼 实时降噪: 关闭";
  }
  const fBankBtn = document.getElementById("bankFemaleBtn");
  const mBankBtn = document.getElementById("bankMaleBtn");
  fBankBtn.className = "act" + (state.gender_bank === "female" ? " sel" : "");
  mBankBtn.className = "act" + (state.gender_bank === "male" ? " sel" : "");
  fBankBtn.textContent = (state.gender_bank === "female" ? "✓ " : "") + "👩 女声角色 (青/中/老年女)";
  mBankBtn.textContent = (state.gender_bank === "male" ? "✓ " : "") + "👨 男声角色 (青/中/老年男)";
  const shiftTxt = (state.applied_shift_st >= 0 ? "+" : "") + state.applied_shift_st + "st";
  const rvcMs = state.npu_infer_ms ? ` · RVC:${state.npu_infer_ms}ms` : "";
  document.getElementById("meterLabel").textContent = `IN:${state.in_peak_db}dB | OUT:${state.out_peak_db}dB | F0:${state.speaker_f0_hz}Hz · 变调:${shiftTxt}${rvcMs}`;

  const customBar = document.getElementById("customModeBar");
  if (state.custom_voice_id) {
    customBar.style.display = "block";
    document.getElementById("customVoiceBadge").textContent = state.custom_voice_name || state.custom_voice_id.slice(0, 8);
  } else {
    customBar.style.display = "none";
  }

  const grid = document.getElementById("slots");
  grid.innerHTML = "";
  for (const s of state.slots) {
    if (s.slot_id === state.active_slot) document.getElementById("activeName").textContent = s.name;
    const el = document.createElement("button");
    el.className = "slot" + (s.slot_id === state.active_slot ? " active" : "");
    el.innerHTML = `<span>${s.name}</span>`;
    el.onclick = async () => {
      _markAction();
      state.active_slot = s.slot_id;
      render();
      const r = await fetch("/api/slot", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({slot_id:s.slot_id})});
      state = await r.json();
      render();
      if (state.has_audition_clip && state.mac_audio && state.mac_audio.anti_howl_active) {
        runCleanAudition(true);
      }
    };
    grid.appendChild(el);
  }
}

async function toggleIc() {
  _markAction();
  const nextIc = !state.ic_mode;
  state.ic_mode = nextIc;
  render();
  const r = await fetch("/api/ic_ooc", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({ic_mode:nextIc})});
  state = await r.json();
  render();
}
function _renderEmoMode(on) {
  const offBtn = document.getElementById("emoOffBtn");
  const onBtn = document.getElementById("emoOnBtn");
  const b = document.getElementById("emoModeBadge");
  offBtn.className = "act" + (!on ? " sel" : "");
  onBtn.className = "act" + (on ? " emo-sel" : "");
  offBtn.textContent = (!on ? "✓ " : "") + "🎛️ 没情感（实时变声 / 可唱歌）";
  onBtn.textContent = (on ? "✓ " : "") + "🔥 有情感（全量 ASR → 情感演绎 TTS）";
  if (!on) {
    b.textContent = "没情感 · 实时变声滤镜 (可唱歌)";
    b.className = "badge ok";
  } else {
    b.textContent = "有情感 · 全量 ASR → 情绪演绎 TTS (耳返直通已静音)";
    b.className = "badge warn";
  }
}
async function setEmotionMode(enabled) {
  _markAction();
  state.emotion_enabled = Boolean(enabled);
  state.emotion_slider = enabled ? 85 : 0;
  _renderEmoMode(enabled);
  const r = await fetch("/api/emotion", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({enabled:Boolean(enabled)})});
  state = await r.json();
  render();
}
async function postSession(payload) {
  await fetch("/api/session", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(payload)});
  refresh();
}
async function submitKpNote() {
  const el = document.getElementById("kpNoteIn");
  const txt = el.value.trim();
  if (!txt) return;
  el.value = "";
  await postSession({kp_note: txt});
}
async function applyMacRouting(extra) {
  _markAction();
  const body = Object.assign({
    preferred_in: document.getElementById("macInSel").value,
    preferred_out: document.getElementById("macOutSel").value,
  }, extra || {});
  const r = await fetch("/api/mac_routing", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body)});
  state = await r.json();
  render();
}
async function toggleMacMonitor() {
  const cur = state.mac_audio ? state.mac_audio.monitor_enabled : true;
  await applyMacRouting({monitor_enabled: !cur});
}
async function toggleMacVirtual() {
  const cur = state.mac_audio ? state.mac_audio.virtual_enabled : true;
  await applyMacRouting({virtual_enabled: !cur});
}
async function forceLiveSpeaker() {
  await applyMacRouting({force_live_speaker: true, monitor_enabled: true});
}
async function rescanPhoneMic() {
  const btn = document.getElementById("rescanPhoneBtn");
  btn.disabled = true;
  btn.textContent = "⏳ 正在连接手机麦...";
  try {
    const r = await fetch("/api/mac_rescan_phone", {method:"POST", headers:{"Content-Type":"application/json"}, body:"{}"});
    const d = await r.json();
    if (d.message) document.getElementById("statusMsg").textContent = d.message;
  } catch (_) {}
  btn.disabled = false;
  btn.textContent = "📱 重连手机麦/刷新";
  await refresh();
}
let _auditionBusy = false;
async function runCleanAudition(replayOnly) {
  if (_auditionBusy) return;
  _auditionBusy = true;
  const btn = document.getElementById("recAuditionBtn");
  const repBtn = document.getElementById("replayAuditionBtn");
  btn.disabled = true;
  repBtn.disabled = true;
  try {
    if (!replayOnly) {
      await fetch("/api/audition/start", {method:"POST"});
      for (let s = 4; s >= 1; s--) {
        btn.textContent = `🔴 正在录纯净干声 (${s}s)... 请正常说话/唱歌`;
        await new Promise(r => setTimeout(r, 1000));
      }
      btn.textContent = "⚡ 正在通过 Khadas 滤镜回放...";
      await fetch("/api/audition/play", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({stop_record:true})});
    } else {
      repBtn.textContent = "🔊 正在用当前角色回放...";
      await fetch("/api/audition/play", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({stop_record:false})});
    }
  } catch (_) {}
  btn.textContent = "🎙️ 录 4 秒纯净试听回放（外放不串本人原声）";
  repBtn.textContent = "🔁 用当前角色重听刚才那段话";
  btn.disabled = false;
  _auditionBusy = false;
  await refresh();
}
async function toggleSystemBlackHole() {
  const sysIn = (state.mac_audio && state.mac_audio.system_default_input) || "";
  const isBh = sysIn.toLowerCase().includes("blackhole");
  await applyMacRouting({hijack_system_mic: !isBh});
}
async function setSpeakerProfile(profile) {
  _markAction();
  state.speaker_profile = profile;
  render();
  const r = await fetch("/api/speaker_profile", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({profile})});
  state = await r.json();
  render();
}
async function toggleDenoise() {
  _markAction();
  const nextDn = !Boolean(state.denoise_enabled);
  state.denoise_enabled = nextDn;
  render();
  const r = await fetch("/api/denoise", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({enabled: nextDn})});
  state = await r.json();
  render();
}
async function setGenderBank(bank) {
  _markAction();
  const r = await fetch("/api/gender_bank", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({bank})});
  state = await r.json();
  render();
  document.getElementById("statusMsg").textContent = bank === "male"
    ? "已切至【男声说话人年龄组】（少年/叔音/老者）；若你是女声想变真男声，请用下方 ElevenLabs 捏声。"
    : "已切至【女声说话人年龄组】（少女/熟女/老妪）。";
}
async function setStsMode(enabled) {
  await fetch("/api/forge/sts_mode", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({enabled})});
  refresh();
}

async function runElevenLabsForge() {
  const btn = document.getElementById("forgeBtn");
  const mode = document.getElementById("forgeMode").value;
  const p = document.getElementById("prompt").value.trim() || (targetGender === "male" ? "低沉磁性自然的成年男性声音，吐字清晰" : "自然灵动的成年女性声音，吐字清晰");
  const previewText = document.getElementById("previewText").value.trim();
  const strength = Number(document.getElementById("strengthRange").value) / 100.0;
  const preshiftMode = document.getElementById("preshiftSel").value;

  btn.disabled = true;
  document.getElementById("candidates").innerHTML = "";

  try {
    if (mode === "morph") {
      await fetch("/api/record/start", {method:"POST"});
      for (let sec = 12; sec >= 1; sec--) {
        btn.textContent = `🔴 正在采集本人声纹 (${sec}s)... 请对着麦克风自然说话`;
        await new Promise(r => setTimeout(r, 1000));
      }
    }
    btn.textContent = "☁️ ElevenLabs 正在捏制 3 组候选音色 (~8s)...";
    document.getElementById("statusMsg").textContent = `正在按【${targetGender === 'male' ? '男声' : (targetGender === 'female' ? '女声' : '奇幻生物')}】调用 ElevenLabs ttv_v3 生成 3 组试听样本...`;

    const r = await fetch("/api/forge/design", {
      method:"POST",
      headers:{"Content-Type":"application/json"},
      body:JSON.stringify({
        prompt: p,
        target_gender: targetGender,
        style_key: selectedStyleKey,
        use_recording: mode === "morph",
        preshift: preshiftMode,
        prompt_strength: strength,
        preview_text: previewText
      })
    });
    const d = await r.json();
    if (!r.ok || !d.previews) throw new Error(d.error || "生成失败");

    const box = document.getElementById("candidates");
    d.previews.forEach((cand, idx) => {
      const row = document.createElement("div");
      row.style.cssText = "display:flex;align-items:center;gap:8px;background:#0f172a;padding:8px;border-radius:10px;border:1px solid #334155;";
      const aud = document.createElement("audio");
      aud.controls = true;
      aud.src = `data:${cand.media_type};base64,${cand.audio_base_64}`;
      aud.style.flex = "1";
      const useBtn = document.createElement("button");
      useBtn.className = "act pri";
      useBtn.style.flex = "0 0 auto";
      useBtn.textContent = `选样本 ${idx+1} 上板`;
      useBtn.onclick = () => selectCandidate(cand.generated_voice_id, p);
      row.appendChild(aud);
      row.appendChild(useBtn);
      box.appendChild(row);
    });
    document.getElementById("statusMsg").textContent = `已生成 ${d.previews.length} 组 ElevenLabs 样本！先点播放试听，满意后点“选样本上板”。`;
  } catch (e) {
    document.getElementById("statusMsg").textContent = "样本生成失败: " + e.message;
  }
  btn.disabled = false;
  onForgeModeChange();
}

async function selectCandidate(genId, promptTxt) {
  document.getElementById("statusMsg").textContent = "正在保存 ElevenLabs 音色、测算声学基频并合成角色真笑切片上板...";
  try {
    const r = await fetch("/api/forge/select", {
      method:"POST",
      headers:{"Content-Type":"application/json"},
      body:JSON.stringify({generated_voice_id:genId, prompt:promptTxt, target_gender:targetGender})
    });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || "保存失败");
    document.getElementById("statusMsg").textContent = d.message || "已锁定上板！";
    refresh();
  } catch (e) {
    document.getElementById("statusMsg").textContent = "上板失败: " + e.message;
  }
}

async function mountSavedVoice() {
  const sel = document.getElementById("savedVoicesSel");
  const opt = sel.options[sel.selectedIndex];
  if (!opt || !opt.value) return;
  document.getElementById("statusMsg").textContent = `正在挂载 ElevenLabs 音色【${opt.dataset.name || opt.value}】并生成专属真笑与声学配置...`;
  try {
    const r = await fetch("/api/forge/mount_existing", {
      method:"POST",
      headers:{"Content-Type":"application/json"},
      body:JSON.stringify({voice_id:opt.value, name:opt.dataset.name || "自选音色", target_gender:targetGender})
    });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || "挂载失败");
    document.getElementById("statusMsg").textContent = d.message;
    refresh();
  } catch (e) {
    document.getElementById("statusMsg").textContent = "挂载失败: " + e.message;
  }
}

async function uploadCloneFile(ev) {
  const file = ev.target.files && ev.target.files[0];
  if (!file) return;
  const vname = document.getElementById("cloneName").value.trim() || file.name.replace(/\\.[^.]+$/, "");
  document.getElementById("statusMsg").textContent = `正在上传 ${file.name} 到 ElevenLabs 克隆音色并上板...`;
  try {
    const b64 = await new Promise((res, rej) => {
      const fr = new FileReader();
      fr.onload = () => res(String(fr.result).split(",")[1] || "");
      fr.onerror = rej;
      fr.readAsDataURL(file);
    });
    const r = await fetch("/api/forge/clone_upload", {
      method:"POST",
      headers:{"Content-Type":"application/json"},
      body:JSON.stringify({name:vname, filename:file.name, mime_type:file.type || "audio/wav", audio_base64:b64, target_gender:targetGender})
    });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || "克隆失败");
    document.getElementById("statusMsg").textContent = d.message;
    await loadSavedElevenVoices();
    refresh();
  } catch (e) {
    document.getElementById("statusMsg").textContent = "克隆失败: " + e.message;
  }
  ev.target.value = "";
}

let _volTimer = null;
function setVol(v) {
  _volDraggingUntil = Date.now() + 900;
  document.getElementById("volLabel").textContent = v + "%";
  clearTimeout(_volTimer);
  _volTimer = setTimeout(() => {
    fetch("/api/volume", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({volume_pct:Number(v)})});
  }, 80);
}
async function setMicSrc(src) {
  await fetch("/api/input_source", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({source:src})});
  refresh();
}

setTargetGender("male", true);
setInterval(() => refresh(false), 1200);
refresh(true);
</script>
</body>
</html>
"""


class DockStateController:
    def __init__(
        self,
        start_audio: bool = True,
        initial_vol_pct: int = 55,
        load_neural: Optional[bool] = None,
    ) -> None:
        self.is_mac = (sys.platform == "darwin")
        self.npu_rvc: Any = None
        self.recording_active = False
        self._rec_chunks: List[np.ndarray] = []
        self.audition_recording = False
        self._audition_chunks: List[np.ndarray] = []
        self._last_audition_raw_48k: Optional[np.ndarray] = None
        self._audio_lifecycle_lock = threading.RLock()
        self.session_id = "default"
        self.emotion_engine = EmotionEngine()
        self.emotion_status = "当前为【没情感】：运行低延迟实时 RVC / 声音滤镜（正常说话与唱歌；自捏声线走原词真声 STS）。"
        self._user_adjusted_vol = False

        want_neural = start_audio if load_neural is None else bool(load_neural)
        cv_p = str(_REPO_ROOT / "models" / "contentvec_int8.onnx")
        f0_p = str(_REPO_ROOT / "models" / "swift.onnx")
        init_neural_slots: Dict[str, tuple[str, int]] = {}
        live_neural_slots: set[str] = set()

        if want_neural and self.is_mac:
            # 1. Primary on Apple Silicon: full Applio RVC v2 MPS engine (0.80s ContentVec + FCPE F0 + HiFi-GAN + phase_vocoder SOLA)
            try:
                from edge.rvc_mps_worker import MacMpsRvcWorker

                self.npu_rvc = MacMpsRvcWorker(block_ms=160, target_sr=48000)
                live_neural_slots = set(self.npu_rvc.loaded_slots())
                print("[voice-dock-mac] Initialized Applio MPS RVC v2 engine (.pth):", sorted(live_neural_slots))
            except Exception as mps_exc:
                print("[voice-dock-mac] Applio MPS RVC unavailable, falling back to offline ONNX timbre-lock:", mps_exc)
                hus_onnx = str(_REPO_ROOT / "models" / "husband_npu16.onnx")
                if os.path.exists(hus_onnx):
                    init_neural_slots["husband_custom"] = (hus_onnx, 48000)
                if os.path.exists(cv_p) and os.path.exists(f0_p) and init_neural_slots:
                    try:
                        from edge.rvc_mac_worker import MacOnnxRvcWorker

                        self.npu_rvc = MacOnnxRvcWorker(
                            cv_p,
                            f0_p,
                            slot_models=init_neural_slots,
                            hop_ms=100,
                            model_sr=48000,
                            target_sr=48000,
                        )
                    except Exception as exc:
                        print("[voice-dock-mac] Mac ONNX RVC init skipped:", exc)
        elif want_neural:
            goblin_rknn = str(_REPO_ROOT / "models" / "goblin_32k_16.fp16.rknn")
            if os.path.exists(goblin_rknn):
                init_neural_slots["goblin"] = (goblin_rknn, 32000)
            if os.path.exists(cv_p) and os.path.exists(f0_p) and init_neural_slots:
                try:
                    from edge.rvc_npu_worker import NpuRvcWorker

                    self.npu_rvc = NpuRvcWorker(
                        cv_p,
                        f0_p,
                        slot_models=init_neural_slots,
                        hop_ms=110,
                        model_sr=32000,
                        target_sr=48000,
                    )
                    live_neural_slots = set(init_neural_slots.keys())
                    print("[khadas-voice-dock] Initialized A76-pinned RK3588 NPU RVC engine, preloaded:", sorted(live_neural_slots))
                except Exception as exc:
                    print("[khadas-voice-dock] NPU RVC init skipped:", exc)

        def _vc_hook(audio_48k, slot, _emo, shift_st, formant):
            if slot.harmony_mix > 0.01:
                return self.pipeline.pop_harmony.process(audio_48k, slot.harmony_mix)
            if (
                self.npu_rvc is not None
                and slot.slot_id in self.pipeline.neural_slots
                and self.npu_rvc.has_slot(slot.slot_id)
            ):
                return self.npu_rvc.push_and_pull(
                    audio_48k,
                    pitch_shift_st=shift_st,
                    slot_id=slot.slot_id,
                )
            return self.pipeline.pitch_shifter.process(audio_48k, shift_st, formant_scale=formant)

        self.pipeline = EdgeVoicePipeline(
            sample_rate=48000,
            vc_fn=_vc_hook,
        )
        self.pipeline.neural_slots = set(live_neural_slots)
        self._timbre_lock_slots: set[str] = set(live_neural_slots) | {
            sid for sid in init_neural_slots if self.npu_rvc is not None and self.npu_rvc.has_slot(sid)
        }

        self.pipeline.on_sts_utterance = self._dispatch_sts_utterance
        self.pipeline.on_emotion_utterance = self._dispatch_emotion_utterance
        self.lock = threading.Lock()
        self.last_forge_prompt: str = ""
        self.custom_voice_id: str = ""
        self.custom_voice_name: str = ""
        self._custom_state_path = _REPO_ROOT / "models" / "last_custom_voice.json"
        self._restore_saved_custom_voice()
        self.hw_volume_pct: int = max(0, min(90, initial_vol_pct))
        self.mic_source: str = "auto" if self.is_mac else ("headset" if self._prefer_headset_boot() else "auto")
        self.runner: Any = None
        self.pinned_in_name = "未检测到麦克风"
        self.pinned_out_name = "待连接监听设备"
        self._out_card: Optional[int] = None
        self._sts_inflight = threading.Semaphore(2)
        self._emo_inflight = threading.Semaphore(2)

        # Mac CoreAudio routing state
        self.mac_preferred_in: str = "auto"
        self.mac_preferred_out: str = ""
        self.mac_monitor_enabled: bool = True
        self.mac_virtual_enabled: bool = True
        self.mac_force_live_speaker: bool = False
        self.mac_anti_howl_active: bool = False
        self.mac_prev_system_input: str = ""
        self._mac_last_sys_in: str = get_macos_default_input_name() if self.is_mac else ""
        self._mac_last_sys_out: str = get_macos_default_output_name() if self.is_mac else ""
        self._mac_last_out_set: tuple[str, ...] = list_macos_output_names() if self.is_mac else ()
        self._mac_last_in_set: tuple[str, ...] = list_macos_input_names() if self.is_mac else ()
        self._mac_cached_inputs: List[Dict[str, Any]] = []
        self._mac_cached_outputs: List[Dict[str, Any]] = []
        self._mac_cached_has_bh: bool = False
        self._mac_last_sig: tuple[Any, ...] = ()
        self._mac_hotplug_pending_hits: int = 0

        self._sync_wound_targets()
        if start_audio:
            self.start_audio_loop()
            if self.is_mac:
                threading.Thread(target=self._mac_hotplug_watchdog, daemon=True, name="mac-audio-watchdog").start()

    @staticmethod
    def _prefer_headset_boot() -> bool:
        """Default to USB-C headset mic when only onboard PDM + USB-C headset are connected."""
        try:
            caps, plays = list_alsa_devices()
            mic, hp = select_io_pair(caps, plays)
            if mic and hp and "rockchipsoundmi" in mic.card_id.lower():
                if any(c.card == hp.card for c in caps):
                    return True
        except Exception:
            pass
        return False

    def _sync_wound_targets(self) -> Dict[str, Any]:
        targets = compute_wound_voice_targets(self.session_id)
        self.pipeline.set_wound_targets(
            pitch_delta_st=targets["pitch_delta_st"],
            tremor_boost=targets["tremor_boost"],
            reverb_boost=targets["reverb_boost"],
        )
        return targets

    def _dispatch_emotion_utterance(self, utt_48k: np.ndarray, slider_pct: int) -> None:
        """Full 8766 `acted_verbatim` pipeline when 【有情感】 is ON:
        Silero VAD -> Qwen3-ASR (+声学情绪强度) -> 规则情绪/SAN叠加 + 笑哭拟声词真演编译 -> 角色情感 TTS (+ RVC 音色锁定)!
        """
        if not self._emo_inflight.acquire(blocking=False):
            return

        slot = self.pipeline.active_slot
        neural_set = set(self._timbre_lock_slots)

        def _worker() -> None:
            try:
                ov = compute_wound_voice_targets(self.session_id)
                out_48k, plan = self.emotion_engine.process_utterance_48k(
                    utt_48k=utt_48k,
                    slider_pct=slider_pct if slider_pct > 0 else 85,
                    slot=slot,
                    neural_slots=neural_set,
                    rvc_worker=self.npu_rvc,
                    session_overlay=ov,
                    post_fx_fn=lambda a: self.pipeline.apply_offline_slot_fx(a, slot),
                    keyword_only=False,
                    gender_bank=self.pipeline.gender_bank,
                )
                if plan is not None:
                    _, changed = record_turn_fast(self.session_id, plan.raw_text, role="pc")
                    if changed:
                        self._sync_wound_targets()

                if out_48k is not None and plan is not None:
                    # Push acted 48kHz audio directly into sts_fifo (live mic passthrough is muted, so zero double-voice!)
                    gain_comp = np.clip(out_48k / max(0.35, self.pipeline.output_gain), -0.92, 0.92).astype(np.float32)
                    self.pipeline.sts_fifo.push(gain_comp)
                    kw_tag = f" · 拟声真演:{plan.keyword_kind}" if plan.keyword_kind else ""
                    self.emotion_status = (
                        f"✨ 已演绎 ({self.emotion_engine.last_latency_ms}ms) · "
                        f"情绪【{plan.emotion}{kw_tag}】：「{plan.raw_text}」"
                    )
            except Exception as exc:
                self.emotion_status = f"情感演绎异常: {exc}"
                print("[voice-dock] Emotion engine error:", exc)
            finally:
                self._emo_inflight.release()

        threading.Thread(target=_worker, daemon=True).start()

    def trigger_emotion_keyword(self, kind: str) -> Dict[str, Any]:
        """Synthesize dynamic emotional TTS vocalization for `laugh` / `cry` / `whimper` (never static audition WAV)."""
        eff_slider = self.pipeline.emotion_slider if self.pipeline.emotion_slider > 0 else 85
        sample_text = {"laugh": "哈哈哈哈", "cry": "呜呜呜", "whimper": "嘤嘤嘤"}.get(kind, "哈哈哈哈")
        slot = self.pipeline.active_slot
        ov = compute_wound_voice_targets(self.session_id)
        plan = compile_emotional_plan(
            raw_text=sample_text,
            slider_pct=eff_slider,
            session_overlay=ov,
        )
        out_48k = self.emotion_engine.synthesize_from_plan(
            plan=plan,
            slot=slot,
            neural_slots=set(self._timbre_lock_slots),
            rvc_worker=self.npu_rvc,
            post_fx_fn=lambda a: self.pipeline.apply_offline_slot_fx(a, slot),
            is_low_san=bool(ov.get("is_low_san", False)),
            gender_bank=self.pipeline.gender_bank,
        )
        if out_48k is None or len(out_48k) == 0:
            return {"ok": False, "message": "关键词演绎音频生成失败"}
        self.pipeline.laugh_mixer.trigger(out_48k, intensity=0.95)
        msg = f"🎭 已合成【{slot.name}】关键词「{sample_text}」({plan.emotion})"
        self.emotion_status = msg
        return {"ok": True, "message": msg, "tier": plan.tier, "emotion": plan.emotion}

    def _dispatch_sts_utterance(self, utt_48k: np.ndarray, voice_id: str) -> None:
        """Stream recorded phrase through ElevenLabs STS (`pcm_24000` -> 48kHz) into headphone FIFO."""
        if not self._sts_inflight.acquire(blocking=False):
            return

        def _worker() -> None:
            try:
                wav_16k = float32_to_wav_bytes(utt_48k[::3], sample_rate=16000)
                for chunk_48k in stream_sts_pcm_48k(voice_id, wav_16k, stability=0.45, style=0.38):
                    gain_comp = np.clip(chunk_48k / max(0.38, self.pipeline.output_gain), -0.92, 0.92).astype(np.float32)
                    self.pipeline.sts_fifo.push(gain_comp)
            except Exception as exc:
                self.emotion_status = f"自捏声线 STS 异常: {exc}"
                print("[khadas-voice-dock] ElevenLabs STS stream error:", exc)
            finally:
                self._sts_inflight.release()

        threading.Thread(target=_worker, daemon=True).start()

    def _on_audio_block(self, mono_48k: np.ndarray) -> np.ndarray:
        if self.recording_active:
            if len(self._rec_chunks) < 2500:
                self._rec_chunks.append(mono_48k.copy())
        if self.audition_recording:
            if len(self._audition_chunks) < 1200:
                self._audition_chunks.append(mono_48k.copy())
            # Mute output while capturing clean dry audition audio so open speakers NEVER bleed into mic!
            self.pipeline.last_block_has_event_audio = False
            return np.zeros_like(mono_48k, dtype=np.float32)
        return self.pipeline.process_block(mono_48k)

    def start_audition_capture(self) -> None:
        with self.lock:
            self._audition_chunks = []
            self.pipeline.sts_fifo.clear()
            self.audition_recording = True

    def play_audition_through_active_slot(self, stop_record: bool = True) -> Dict[str, Any]:
        with self.lock:
            if stop_record:
                self.audition_recording = False
                if self._audition_chunks:
                    self._last_audition_raw_48k = np.concatenate(self._audition_chunks).astype(np.float32)
            raw_48k = self._last_audition_raw_48k.copy() if self._last_audition_raw_48k is not None else None
            slot_id = self.pipeline.active_slot_id
            slot_name = self.pipeline.active_slot.name
            gender_bank = self.pipeline.gender_bank

        if raw_48k is None or len(raw_48k) < 2400:
            return {"ok": False, "error": "未录到足够音频"}

        wt = compute_wound_voice_targets(self.session_id)
        active_slot_obj = self.pipeline.slots[slot_id]

        # 1. When 【有情感】 is ON: audition runs the full ASR -> Emotion Acting -> TTS (+ RVC timbre lock) chain!
        if self.pipeline.emotion_enabled or self.pipeline.emotion_slider > 0:
            out_48k, plan = self.emotion_engine.process_utterance_48k(
                utt_48k=raw_48k,
                slider_pct=self.pipeline.emotion_slider if self.pipeline.emotion_slider > 0 else 85,
                slot=active_slot_obj,
                neural_slots=set(self._timbre_lock_slots),
                rvc_worker=self.npu_rvc,
                session_overlay=wt,
                post_fx_fn=lambda a: self.pipeline.apply_offline_slot_fx(a, active_slot_obj),
                keyword_only=False,
                gender_bank=gender_bank,
            )
            if out_48k is None or len(out_48k) == 0:
                return {"ok": False, "error": "未识别到清晰人声台词"}
            out_48k = np.clip(out_48k / max(0.35, self.pipeline.output_gain), -0.92, 0.92).astype(np.float32)
            self.pipeline.sts_fifo.clear()
            self.pipeline.sts_fifo.push(out_48k)
            if plan is not None:
                self.emotion_status = f"✨ 试听已演绎 ({self.emotion_engine.last_latency_ms}ms) · 情绪【{plan.emotion}】：「{plan.raw_text}」"
            return {"ok": True, "slot": slot_name, "seconds": round(len(raw_48k) / 48000.0, 1), "engine": "emotion_tts"}

        # 2. When `custom_forged` has a mounted voice_id in 【没情感】: stream directly via ElevenLabs Verbatim STS!
        if slot_id == "custom_forged" and active_slot_obj.elevenlabs_voice_id:
            wav_16k = float32_to_wav_bytes(raw_48k[::3], sample_rate=16000)
            self.pipeline.sts_fifo.clear()
            got_any = False
            for chunk_48k in stream_sts_pcm_48k(active_slot_obj.elevenlabs_voice_id, wav_16k, stability=0.45, style=0.38):
                got_any = True
                self.pipeline.sts_fifo.push(np.clip(chunk_48k / max(0.35, self.pipeline.output_gain), -0.92, 0.92).astype(np.float32))
            if not got_any:
                return {"ok": False, "error": "自捏声线 STS 未返回音频"}
            return {"ok": True, "slot": slot_name, "seconds": round(len(raw_48k) / 48000.0, 1), "engine": "elevenlabs_sts"}

        # 3. If backed by a real trained neural RVC `.pth` model, render the 4s audition directly through Applio MPS RVC!
        if (
            self.npu_rvc is not None
            and slot_id in self.pipeline.neural_slots
            and self.npu_rvc.has_slot(slot_id)
            and hasattr(self.npu_rvc, "convert_utterance_48k")
        ):
            from edge.dsp_pipeline import RealtimeRnnoiseVad, _biquad_filter, _biquad_highpass_coeffs

            hp_b, hp_a = _biquad_highpass_coeffs(70.0, 48000)
            dry_clean, _ = _biquad_filter(raw_48k, hp_b, hp_a, np.zeros(2, dtype=np.float64))
            if self.pipeline.denoise_enabled:
                offline_rnn = RealtimeRnnoiseVad(48000)
                cleaned_frames: List[np.ndarray] = []
                for off in range(0, len(dry_clean), 480):
                    seg = dry_clean[off : off + 480]
                    if len(seg) < 480:
                        seg_pad = np.pad(seg, (0, 480 - len(seg)))
                        c_seg, _, _ = offline_rnn.process(seg_pad, enabled=True)
                        cleaned_frames.append(c_seg[: len(seg)])
                    else:
                        c_seg, _, _ = offline_rnn.process(seg, enabled=True)
                        cleaned_frames.append(c_seg)
                dry_clean = np.concatenate(cleaned_frames) if cleaned_frames else dry_clean
            # Deterministic, mic-invariant semitone shift matching live RVC headphones 100%
            f0_key = int(self.pipeline.compute_neural_rvc_key(slot_id)) + int(round(wt["pitch_delta_st"]))
            out_48k = self.npu_rvc.convert_utterance_48k(dry_clean, slot_id=slot_id, pitch_shift_st=float(f0_key))
            out_48k = self.pipeline.apply_offline_slot_fx(out_48k, self.pipeline.slots[slot_id])
            out_48k = np.clip(out_48k / max(0.35, self.pipeline.output_gain), -0.92, 0.92).astype(np.float32)
            self.pipeline.sts_fifo.clear()
            self.pipeline.sts_fifo.push(out_48k)
            return {"ok": True, "slot": slot_name, "seconds": round(len(raw_48k) / 48000.0, 1), "engine": "rvc_mps", "f0_up_key": f0_key}

        # Otherwise run a fresh clean Khadas EdgeVoicePipeline over the captured dry audio
        sim_pipe = EdgeVoicePipeline(sample_rate=48000)
        sim_pipe.gender_bank = gender_bank
        sim_pipe.speaker_profile = self.pipeline.speaker_profile
        sim_pipe.denoise_enabled = self.pipeline.denoise_enabled
        sim_pipe.slots[slot_id] = self.pipeline.slots[slot_id]
        sim_pipe.active_slot_id = slot_id
        sim_pipe.set_wound_targets(wt["pitch_delta_st"], wt["tremor_boost"], wt["reverb_boost"])

        rendered_blocks: List[np.ndarray] = []
        # Pad 15 blocks (150ms) tail to flush RubberBand lookahead FIFO cleanly
        padded = np.pad(raw_48k, (0, 480 * 15))
        for off in range(0, len(padded) - 480 + 1, 480):
            rendered_blocks.append(sim_pipe.process_block(padded[off : off + 480]))
        for obj in (sim_pipe, sim_pipe.pop_harmony):
            for item in vars(obj).values():
                if hasattr(item, "_state") and hasattr(item, "close"):
                    item.close()

        # Compensate `output_gain` because `sts_fifo` will also pass through `output_gain` once on playback
        out_48k = np.concatenate(rendered_blocks)[480 * 2 : len(raw_48k) + 480 * 2] / max(0.25, self.pipeline.output_gain)
        out_48k = np.clip(out_48k, -0.92, 0.92).astype(np.float32)
        self.pipeline.sts_fifo.clear()
        self.pipeline.sts_fifo.push(out_48k)
        return {"ok": True, "slot": slot_name, "seconds": round(len(raw_48k) / 48000.0, 1)}

    def start_recording(self) -> None:
        with self.lock:
            self._rec_chunks = []
            self.recording_active = True

    def stop_recording_wav_16k(self) -> tuple[Optional[bytes], float]:
        with self.lock:
            self.recording_active = False
            chunks = list(self._rec_chunks)
        if not chunks:
            return None, 0.0
        full_48k = np.concatenate(chunks)
        dur = round(len(full_48k) / 48000.0, 1)
        wav_bytes = float32_to_wav_bytes(full_48k[::3], sample_rate=16000)
        return wav_bytes, dur

    def mount_elevenlabs_voice(self, voice_id: str, label: str, target_gender: str) -> Dict[str, Any]:
        """Mount a forged/cloned ElevenLabs `voice_id` onto `custom_forged` as 100% genuine cloud voice (STS / TTS).

        Never applies a fake `-8.5st` local RubberBand DSP pitch shift so ear-return never leaks distorted low audio!
        """
        short_label = label.strip()[:16] or voice_id[:8]
        with self.lock:
            self.custom_voice_id = voice_id
            self.custom_voice_name = short_label
            self.last_forge_prompt = label
            slot = VoiceSlot(
                slot_id="custom_forged",
                name=f"🎛️ 自捏 · {short_label}",
                gender_group="shared",
                pitch_semitones=0.0,
                target_f0_hz=0.0,
                formant_scale=1.0,
                reverb_wet=0.0,
                transient_boost=0.0,
                elevenlabs_voice_id=voice_id,
                target_gender=target_gender,
            )
            self.pipeline.slots["custom_forged"] = slot
            self.pipeline.active_slot_id = "custom_forged"
            self.pipeline.sts_fifo.clear()
            self.pipeline._sts_utt_chunks = []
            self.pipeline._emo_utt_chunks = []
            self.pipeline.custom_sts_enabled = True
        try:
            self._custom_state_path.parent.mkdir(parents=True, exist_ok=True)
            self._custom_state_path.write_text(
                json.dumps(
                    {"voice_id": voice_id, "label": label, "short_label": short_label, "target_gender": target_gender},
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
        except Exception:
            pass
        return {
            "ok": True,
            "voice_id": voice_id,
            "sts_enabled": True,
            "message": f"已挂载自捏真声【{short_label}】！【没情感】下走原词真声同传 STS，【有情感】下走 ASR → 情绪演绎 → 自捏真声 TTS（无端侧 -8.5st 假滤镜串音）。",
        }

    def _restore_saved_custom_voice(self) -> None:
        if not self._custom_state_path.exists():
            return
        try:
            saved = json.loads(self._custom_state_path.read_text(encoding="utf-8"))
            vid = str(saved.get("voice_id") or "").strip()
            if not vid:
                return
            short_label = str(saved.get("short_label") or saved.get("label") or vid[:8]).strip()[:16]
            self.custom_voice_id = vid
            self.custom_voice_name = short_label
            self.last_forge_prompt = str(saved.get("label") or "")
            self.pipeline.slots["custom_forged"] = VoiceSlot(
                slot_id="custom_forged",
                name=f"🎛️ 自捏 · {short_label}",
                gender_group="shared",
                pitch_semitones=0.0,
                elevenlabs_voice_id=vid,
                target_gender=str(saved.get("target_gender") or "male"),
            )
            self.pipeline.custom_sts_enabled = True
        except Exception:
            pass

    def _apply_safe_mixer(self, card: int, vol_pct: int, enable_headset_mic: bool = False) -> None:
        vol_pct = max(10, min(75, int(vol_pct)))
        self.hw_volume_pct = vol_pct
        for ctrl in ("PCM", "Headphone", "Speaker", "Master"):
            subprocess.run(["amixer", "-c", str(card), "sset", ctrl, f"{vol_pct}%", "unmute"], capture_output=True)
        if enable_headset_mic:
            subprocess.run(["amixer", "-c", str(card), "sset", "Mic", "100%", "unmute"], capture_output=True)
        else:
            subprocess.run(["amixer", "-c", str(card), "sset", "Mic", "0%", "mute"], capture_output=True)

    def _mac_hotplug_watchdog(self) -> None:
        """Single-threaded low-frequency CoreAudio monitor (3.0s cadence, debounced to prevent Bluetooth stream thrashing)."""
        while True:
            time.sleep(3.0)
            try:
                cur_sys_in = get_macos_default_input_name()
                cur_sys_out = get_macos_default_output_name()
                cur_outs = list_macos_output_names()
                cur_ins = list_macos_input_names()
                if cur_sys_in and self.mic_source != "headset":
                    # If macOS auto-switched Default Input onto newly connected AirPods/Bluetooth headset (24kHz HFP),
                    # release it back to built-in Mac mic immediately without interrupting our active streams!
                    from edge.coreaudio_duplex import is_bluetooth_headset_name

                    if is_bluetooth_headset_name(cur_sys_in) and "blackhole" not in cur_sys_in.lower():
                        builtin_name = next(
                            (n for n in cur_ins if ("macbook" in n.lower() or "built-in" in n.lower() or "内置" in n.lower()) and not is_bluetooth_headset_name(n)),
                            "",
                        )
                        if builtin_name and set_macos_default_input(builtin_name):
                            print(f"[voice-dock-mac] Released Bluetooth HFP system input ({cur_sys_in!r} -> {builtin_name!r}) to preserve 48kHz A2DP output")
                            cur_sys_in = builtin_name
                self._mac_last_sys_in = cur_sys_in or self._mac_last_sys_in
                with self._audio_lifecycle_lock:
                    runner = self.runner
                    mon_ok = True
                    if runner is not None and getattr(runner, "_mon_stream", None) is not None:
                        try:
                            mon_ok = bool(runner._mon_stream.active)
                        except Exception:
                            mon_ok = False
                    healthy = bool(
                        runner is not None
                        and getattr(runner, "running", False)
                        and mon_ok
                        and not getattr(runner, "last_error", "")
                    )
                    topo_changed = bool(
                        (cur_outs and cur_outs != self._mac_last_out_set)
                        or (cur_ins and cur_ins != self._mac_last_in_set)
                    )
                    out_changed = bool(
                        cur_sys_out
                        and cur_sys_out != self._mac_last_sys_out
                        and "blackhole" not in cur_sys_out.lower()
                    )
                    if healthy and not out_changed and not topo_changed:
                        self._mac_hotplug_pending_hits = 0
                        continue

                    # Require 2 consecutive 3.0s polls for topology/default-output transitions while stream is healthy,
                    # preventing transient Bluetooth A2DP/HFP handshakes from tearing down CoreAudio repeatedly.
                    if healthy:
                        self._mac_hotplug_pending_hits += 1
                        if self._mac_hotplug_pending_hits < 2:
                            continue
                    self._mac_hotplug_pending_hits = 0

                    if out_changed:
                        print(f"[voice-dock-mac] macOS default output changed ({self._mac_last_sys_out!r} -> {cur_sys_out!r}), following newly connected headphones...")
                        self.mac_preferred_out = ""
                        self._mac_last_sys_out = cur_sys_out
                    elif topo_changed:
                        if self.mac_preferred_out and cur_outs and not any(self.mac_preferred_out.lower() in n.lower() for n in cur_outs):
                            self.mac_preferred_out = ""
                        if self.mac_preferred_in not in ("", "auto") and cur_ins and not any(self.mac_preferred_in.lower() in n.lower() for n in cur_ins):
                            self.mac_preferred_in = "auto"
                        # If our pinned active input & monitor devices are both still present and healthy, skip disruptive stream restart!
                        cur_in_sig, cur_mon_sig, _ = self._mac_last_sig if len(self._mac_last_sig) == 3 else ("", "", "")
                        if (
                            healthy
                            and not out_changed
                            and cur_in_sig in cur_ins
                            and (not cur_mon_sig or cur_mon_sig in cur_outs)
                        ):
                            self._mac_last_out_set = cur_outs
                            self._mac_last_in_set = cur_ins
                            continue
                        print("[voice-dock-mac] CoreAudio active device topology changed, refreshing PortAudio...")
                    else:
                        print("[voice-dock-mac] Audio stream stopped or errored, attempting self-heal...")

                    self._mac_last_out_set = cur_outs
                    self._mac_last_in_set = cur_ins
                    if self.runner is not None:
                        self.runner.stop()
                        self.runner = None
                    reinit_portaudio_devices()
                    self._start_audio_loop_locked()
            except Exception:
                pass

    def start_audio_loop(self) -> None:
        with self._audio_lifecycle_lock:
            self._start_audio_loop_locked()

    def _start_audio_loop_locked(self) -> None:
        if self.runner is not None:
            self.runner.stop()
            self.runner = None

        if self.is_mac:
            self._mac_last_sys_in = get_macos_default_input_name() or self._mac_last_sys_in
            self._mac_last_sys_out = get_macos_default_output_name() or self._mac_last_sys_out
            self._mac_last_out_set = list_macos_output_names() or self._mac_last_out_set
            self._mac_last_in_set = list_macos_input_names() or self._mac_last_in_set
            ins, outs = list_mac_devices()
            if self.mic_source != "headset":
                released_in = release_bluetooth_hfp_input(ins, self._mac_last_sys_in)
                if released_in:
                    print(f"[voice-dock-mac] Switched macOS Default Input off Bluetooth headset -> {released_in!r} (48kHz A2DP preserved)")
                    self._mac_last_sys_in = released_in
            self._mac_cached_inputs = [
                {"index": d.index, "name": d.name, "dedicated": d.is_dedicated_mic}
                for d in ins if not d.is_virtual
            ]
            self._mac_cached_outputs = [
                {"index": d.index, "name": d.name}
                for d in outs if not d.is_virtual
            ]
            self._mac_cached_has_bh = any("blackhole" in o.name.lower() for o in outs)
            mic, mon, virt = select_mac_io(
                ins,
                outs,
                mic_source=self.mic_source,
                preferred_in=self.mac_preferred_in,
                preferred_out=self.mac_preferred_out or None,
            )
            self._mac_last_sig = (
                mic.name if mic else "",
                mon.name if mon else "",
                virt.name if virt else "",
            )
            self.pinned_in_name = mic.name if mic else "未检测到麦克风"
            out_parts = []
            if mon and self.mac_monitor_enabled:
                out_parts.append(mon.name)
            if virt and self.mac_virtual_enabled:
                out_parts.append(f"{virt.name} (虚拟麦)")
            self.pinned_out_name = " + ".join(out_parts) if out_parts else (mon.name if mon else "静音")

            if mic is None:
                return

            # Only mute live open-speaker self-loopback when BOTH input & output are the laptop's built-in mic + built-in speakers!
            # When using the user's phone mic (e.g. HUAWEI Mate XT) or an external USB mic, live speaker output plays directly!
            anti_howl = bool(
                mon is not None
                and mic.is_builtin_mic
                and mon.is_builtin_speaker
                and not self.mac_force_live_speaker
            )
            self.mac_anti_howl_active = anti_howl
            self.pipeline.suppress_vad_when_playing_speakers = bool(
                mon is not None and mon.is_builtin_speaker and self.mac_monitor_enabled
            )

            self.runner = CoreAudioDuplexRunner(
                input_index=mic.index,
                monitor_index=mon.index if mon else None,
                virtual_index=virt.index if virt else None,
                process_cb=self._on_audio_block,
                sample_rate=48000,
                block_frames=480,
                monitor_enabled=self.mac_monitor_enabled,
                virtual_enabled=self.mac_virtual_enabled,
                monitor_volume_pct=self.hw_volume_pct,
                speaker_anti_howl=anti_howl,
                is_event_playback_fn=lambda: bool(
                    self.pipeline.last_block_has_event_audio or self.pipeline.laugh_mixer.is_laughing
                ),
            )
            self.runner.start()
            return

        try:
            caps, plays = list_alsa_devices()
        except FileNotFoundError as exc:
            self.pinned_in_name = f"控制台模式（缺少 {exc.filename}）"
            self.pinned_out_name = "本机音频未启动"
            self._out_card = None
            print(f"[khadas-voice-dock] Audio unavailable: {exc}")
            return
        mic, hp = select_io_pair(caps, plays)
        if self.mic_source == "headset" and hp is not None:
            headset_cap = next((c for c in caps if c.card == hp.card), None)
            if headset_cap is not None:
                mic = headset_cap
        if mic:
            self.pinned_in_name = f"{mic.hw_id} ({mic.card_id})"
        if hp:
            self.pinned_out_name = f"{hp.hw_id} ({hp.card_id})"
            self._out_card = hp.card
        if mic and hp and not any(k in hp.card_id.lower() for k in ("rockchipdp", "rockchiphdmi")):
            use_headset_mic = (mic.card == hp.card)
            self._apply_safe_mixer(hp.card, self.hw_volume_pct, enable_headset_mic=use_headset_mic)
            self.runner = AlsaDuplexRunner(
                capture_hw=mic.hw_id,
                playback_hw=hp.hw_id,
                process_cb=self._on_audio_block,
                sample_rate=48000,
                block_frames=480,
                in_channels=2,
                out_channels=2,
            )
            self.runner.start()

    def set_mic_source(self, src: str) -> None:
        if src not in ("auto", "headset"):
            return
        self.mic_source = src
        self.start_audio_loop()

    def set_volume(self, vol_pct: int) -> None:
        self._user_adjusted_vol = True
        if self.is_mac:
            vol_pct = max(0, min(95, int(vol_pct)))
            self.hw_volume_pct = vol_pct
            if self.runner is not None and hasattr(self.runner, "set_monitor_volume"):
                self.runner.set_monitor_volume(vol_pct)
            return
        vol_pct = max(10, min(75, int(vol_pct)))
        self.hw_volume_pct = vol_pct
        if self._out_card is not None:
            for ctrl in ("PCM", "Headphone", "Speaker", "Master"):
                subprocess.run(["amixer", "-c", str(self._out_card), "sset", ctrl, f"{vol_pct}%", "unmute"], capture_output=True)

    def rescan_and_select_phone_mic(self) -> Dict[str, Any]:
        """Reconnect paired Bluetooth/Continuity phone mic, re-enumerate CoreAudio, and auto-select phone mic if present."""
        if not self.is_mac:
            return {"ok": False, "message": "仅 macOS 支持 CoreAudio 手机麦克风重扫"}
        with self._audio_lifecycle_lock:
            if self.runner is not None:
                self.runner.stop()
                self.runner = None
            reconnect_paired_phone_bluetooth()
            time.sleep(1.0)
            ins, _ = list_mac_devices(force_reinit=True)
            phone_dev = next((d for d in ins if d.is_phone_mic), None)
            # Clear stale dropdown override if user clicks refresh and device is gone
            self.mac_preferred_out = ""
            if phone_dev is not None:
                self.mac_preferred_in = phone_dev.name
                msg = f"📱 已识别并切至手机麦克风：【{phone_dev.name}】"
            else:
                msg = "已刷新音频设备列表，暂未检测到手机麦克风（请将手机解锁或在系统蓝牙/连续互通中点连接后再点一次）"
            self._start_audio_loop_locked()
        snap = self.snapshot()
        snap["message"] = msg
        return snap

    def update_mac_routing(self, data: Dict[str, Any]) -> Dict[str, Any]:
        if not self.is_mac:
            return self.snapshot()
        need_restart = False
        if "preferred_in" in data:
            val = str(data["preferred_in"] or "auto")
            if val != self.mac_preferred_in:
                self.mac_preferred_in = val
                need_restart = True
        if "preferred_out" in data:
            val = str(data["preferred_out"] or "")
            if val != self.mac_preferred_out:
                self.mac_preferred_out = val
                self.mac_force_live_speaker = False
                need_restart = True
        if "monitor_enabled" in data:
            val_b = bool(data["monitor_enabled"])
            if val_b != self.mac_monitor_enabled:
                self.mac_monitor_enabled = val_b
                need_restart = True
        if "virtual_enabled" in data:
            val_b = bool(data["virtual_enabled"])
            if val_b != self.mac_virtual_enabled:
                self.mac_virtual_enabled = val_b
                need_restart = True
        if "force_live_speaker" in data:
            self.mac_force_live_speaker = bool(data["force_live_speaker"])
            need_restart = True

        if "hijack_system_mic" in data:
            want_bh = bool(data["hijack_system_mic"])
            cur_sys = get_macos_default_input_name()
            _, outs = list_mac_devices()
            bh_dev = next((o for o in outs if "blackhole" in o.name.lower()), None)
            if want_bh and bh_dev is not None:
                if "blackhole" not in cur_sys.lower():
                    self.mac_prev_system_input = cur_sys
                self.mac_virtual_enabled = True
                set_macos_default_input(bh_dev.name)
                need_restart = True
            elif not want_bh:
                restore = self.mac_prev_system_input
                if not restore or "blackhole" in restore.lower():
                    ins, _ = list_mac_devices()
                    real_mic, _, _ = select_mac_io(ins, outs, preferred_in=self.mac_preferred_in)
                    restore = real_mic.name if real_mic else ""
                if restore:
                    set_macos_default_input(restore)

        if need_restart:
            self.start_audio_loop()
        return self.snapshot()

    def resolve_preshift_semitones(self, preshift_arg: str, target_gender: str) -> float:
        if preshift_arg != "auto":
            try:
                return float(preshift_arg)
            except ValueError:
                pass
        spk_female = (self.pipeline.speaker_profile == "female")
        g = (target_gender or "male").lower()
        if g == "male" and spk_female:
            return -4.5
        if g == "female" and not spk_female:
            return 4.5
        if g == "creature":
            return 5.5
        return 0.0

    def snapshot(self) -> Dict[str, Any]:
        # Pure in-memory snapshot (<0.5ms): NEVER spawns subprocesses or calls PortAudio query_devices()!
        mac_info: Optional[Dict[str, Any]] = None
        if self.is_mac:
            mac_info = {
                "inputs": list(self._mac_cached_inputs),
                "outputs": list(self._mac_cached_outputs),
                "has_blackhole": self._mac_cached_has_bh,
                "preferred_in": self.mac_preferred_in,
                "preferred_out": self.mac_preferred_out,
                "monitor_enabled": self.mac_monitor_enabled,
                "virtual_enabled": self.mac_virtual_enabled,
                "anti_howl_active": self.mac_anti_howl_active,
                "system_default_input": self._mac_last_sys_in,
            }

        with self.lock:
            vis = self.pipeline.visible_slots()
            return {
                "ui_version": "20261225-v15",
                "platform": sys.platform,
                "ic_mode": self.pipeline.crossfader.target_ic,
                "gender_bank": self.pipeline.gender_bank,
                "speaker_profile": self.pipeline.speaker_profile,
                "denoise_enabled": self.pipeline.denoise_enabled,
                "swap_dir": "m2f" if self.pipeline.gender_bank == "male" else "f2m",
                "active_slot": self.pipeline.active_slot_id,
                "emotion_enabled": self.pipeline.emotion_enabled,
                "emotion_slider": self.pipeline.emotion_slider,
                "has_audition_clip": self._last_audition_raw_48k is not None,
                "emotion_status": self.emotion_status,
                "last_transcript": self.emotion_engine.last_transcript,
                "last_emotion": self.emotion_engine.last_emotion,
                "session": get_session_snapshot(self.session_id),
                "mac_audio": mac_info,
                "custom_sts_enabled": self.pipeline.custom_sts_enabled,
                "custom_voice_id": self.custom_voice_id,
                "custom_voice_name": self.custom_voice_name,
                "input_dev": self.pinned_in_name,
                "output_dev": self.pinned_out_name,
                "audio_running": bool(self.runner and self.runner.running),
                "audio_error": self.runner.last_error if self.runner else "",
                "in_peak_db": self.runner.in_peak_db if self.runner else -100.0,
                "out_peak_db": self.runner.out_peak_db if self.runner else -100.0,
                "loop_ms": self.runner.loop_ms if self.runner else 0.0,
                "hw_volume_pct": self.hw_volume_pct,
                "mic_source": self.mic_source,
                "speaker_f0_hz": self.pipeline.speaker_f0_hz,
                "speaker_gender": self.pipeline.speaker_gender,
                "applied_shift_st": self.pipeline.applied_shift_st,
                "slots": [
                    {
                        "slot_id": s.slot_id,
                        "register_hz": (
                            int(round(self.pipeline.target_rvc_f0_hz(s.slot_id)))
                            if s.slot_id in self.pipeline.neural_slots and s.slot_id in self.pipeline._rvc_registers
                            else self.pipeline._registers.get(s.slot_id, s.target_f0_hz)
                        ),
                        "name": (
                            "女地精 · 尖利狡猾女声"
                            if (s.slot_id == "goblin" and self.pipeline.gender_bank == "female")
                            else s.name
                        ),
                        "pitch": (
                            9.0
                            if (s.slot_id == "goblin" and self.pipeline.gender_bank == "female")
                            else (
                                s.male_pitch_semitones
                                if (self.pipeline.gender_bank == "male" and s.male_pitch_semitones is not None)
                                else s.pitch_semitones
                            )
                        ),
                    }
                    for s in vis
                ],
                "last_forge_prompt": self.last_forge_prompt,
                "npu_slots": sorted(self.pipeline.neural_slots),
                "timbre_lock_slots": sorted(self._timbre_lock_slots),
                "npu_infer_ms": round(self.npu_rvc.last_infer_ms, 1) if self.npu_rvc else 0.0,
                "rvc_buffer_ms": getattr(self.npu_rvc, "buffer_ms", None),
                "rvc_block_ms": getattr(self.npu_rvc, "block_ms", None),
                "npu_underruns": int(self.npu_rvc.underruns) if self.npu_rvc else 0,
                "ts": time.time(),
            }

    def reload_rknn_slot(
        self,
        slot_id: str,
        rknn_path: str,
        model_sr: int = 32000,
        enable_neural: bool = True,
        display_name: str = "",
    ) -> Dict[str, Any]:
        if self.npu_rvc is None:
            raise RuntimeError("NPU RVC worker is not available on this host")
        if not os.path.exists(rknn_path):
            raise FileNotFoundError(f"RKNN model not found: {rknn_path}")
        self.npu_rvc.register_slot_model(slot_id, rknn_path, model_sr=model_sr)
        for _ in range(40):
            if self.npu_rvc.has_slot(slot_id):
                break
            time.sleep(0.05)
        if not self.npu_rvc.has_slot(slot_id):
            raise TimeoutError(f"NPU slot not ready: {slot_id}")
        with self.lock:
            if enable_neural:
                self.pipeline.neural_slots.add(slot_id)
                self._timbre_lock_slots.add(slot_id)
            else:
                self.pipeline.neural_slots.discard(slot_id)
            if display_name and slot_id in self.pipeline.slots:
                self.pipeline.slots[slot_id].name = display_name
        return {
            "ok": True,
            "slot_id": slot_id,
            "rknn_path": rknn_path,
            "npu_slots": sorted(self.pipeline.neural_slots),
        }

    def reload_pth_slots(
        self,
        slot_id: str = "",
        pth_path: str = "",
        target_f0_hz: float = 0.0,
    ) -> Dict[str, Any]:
        """Hot-mount newly trained RVC `.pth` checkpoint(s) into the live Applio MPS engine."""
        if self.npu_rvc is None:
            raise RuntimeError("RVC worker is not initialized")
        if slot_id and pth_path:
            self.npu_rvc.register_slot_model(slot_id, pth_path)
            mounted = self.npu_rvc.slot_pth_map() if hasattr(self.npu_rvc, "slot_pth_map") else {slot_id: pth_path}
        elif hasattr(self.npu_rvc, "reload_discovered_models"):
            mounted = self.npu_rvc.reload_discovered_models()
        else:
            raise RuntimeError("Worker does not support automatic .pth discovery")

        with self.lock:
            for sid in mounted:
                if sid in self.pipeline.slots:
                    self.pipeline.neural_slots.add(sid)
                    self._timbre_lock_slots.add(sid)
            if slot_id and target_f0_hz >= 70.0:
                self.pipeline._rvc_registers[slot_id] = float(target_f0_hz)
                self.pipeline._rvc_locked_keys.pop(slot_id, None)
        return {
            "ok": True,
            "npu_slots": sorted(self.pipeline.neural_slots),
            "models": mounted,
        }


def make_handler(ctrl: DockStateController):
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, payload: Dict[str, Any], code: int = 200) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            try:
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _read_json(self) -> Dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0") or "0")
            return json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}

        def do_GET(self) -> None:
            if self.path == "/" or self.path.startswith("/index.html"):
                raw = TOUCH_UI_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if self.path == "/api/state":
                self._send_json(ctrl.snapshot())
                return
            if self.path == "/api/forge/voices":
                try:
                    self._send_json({"ok": True, "voices": list_elevenlabs_voices()})
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, 500)
                return
            self._send_json({"error": "not_found"}, 404)

        def do_POST(self) -> None:
            data = self._read_json()
            if self.path == "/api/ic_ooc":
                with ctrl.lock:
                    ctrl.pipeline.set_ic_mode(bool(data.get("ic_mode", True)))
                self._send_json(ctrl.snapshot())
                return
            if self.path == "/api/gender_bank":
                with ctrl.lock:
                    ctrl.pipeline.set_gender_bank(str(data.get("bank", "female")))
                self._send_json(ctrl.snapshot())
                return
            if self.path == "/api/speaker_profile":
                with ctrl.lock:
                    ctrl.pipeline.set_speaker_profile(str(data.get("profile", "female")))
                self._send_json(ctrl.snapshot())
                return
            if self.path == "/api/denoise":
                with ctrl.lock:
                    ctrl.pipeline.set_denoise_enabled(bool(data.get("enabled", True)))
                self._send_json(ctrl.snapshot())
                return
            if self.path == "/api/swap_dir":
                # Backward-compatible handler if an older cached tab clicks swap_dir before hard reload
                d = str(data.get("dir", "f2m"))
                with ctrl.lock:
                    ctrl.pipeline.set_gender_bank("male" if d == "m2f" else "female")
                self._send_json(ctrl.snapshot())
                return
            if self.path == "/api/slot":
                sid = str(data.get("slot_id", ""))
                with ctrl.lock:
                    if sid in ctrl.pipeline.slots:
                        ctrl.pipeline.active_slot_id = sid
                self._send_json(ctrl.snapshot())
                return
            if self.path == "/api/laugh":
                res = ctrl.trigger_emotion_keyword("laugh")
                self._send_json(res)
                return
            if self.path == "/api/emotion":
                if "enabled" in data:
                    en = bool(data.get("enabled", False))
                    with ctrl.lock:
                        ctrl.pipeline.set_emotion_mode(en)
                        ctrl.pipeline.sts_fifo.clear()
                        if not en:
                            ctrl.emotion_status = "当前为【没情感】：运行低延迟实时 RVC / 声音滤镜（正常说话与唱歌；自捏声线走原词真声 STS）。"
                        else:
                            ctrl.emotion_status = "🔥 已开启【有情感】：耳返实时直通已静音，说完每句话自动经 ASR + 声学情绪识别 → 情绪/笑哭编译 → 角色情感 TTS 输出。"
                elif "slider" in data:
                    val = int(data.get("slider", 0))
                    with ctrl.lock:
                        ctrl.pipeline.set_emotion_slider(val)
                        ctrl.pipeline.sts_fifo.clear()
                        if val == 0:
                            ctrl.emotion_status = "当前为【没情感】：运行低延迟实时 RVC / 声音滤镜（正常说话与唱歌；自捏声线走原词真声 STS）。"
                        else:
                            ctrl.emotion_status = "🔥 已开启【有情感】：耳返实时直通已静音，说完每句话自动经 ASR + 声学情绪识别 → 情绪/笑哭编译 → 角色情感 TTS 输出。"
                if "trigger" in data:
                    res = ctrl.trigger_emotion_keyword(str(data["trigger"]))
                    self._send_json(res)
                    return
                self._send_json(ctrl.snapshot())
                return
            if self.path == "/api/session":
                if data.get("reset"):
                    reset_session(ctrl.session_id)
                else:
                    apply_manual_event(
                        session_id=ctrl.session_id,
                        hp_delta=int(data.get("hp_delta", 0) or 0),
                        san_delta=int(data.get("san_delta", 0) or 0),
                        add_condition=str(data.get("add_condition", "") or ""),
                        remove_condition=str(data.get("remove_condition", "") or ""),
                        kp_note=str(data.get("kp_note", "") or ""),
                    )
                ctrl._sync_wound_targets()
                self._send_json(ctrl.snapshot())
                return
            if self.path == "/api/mac_routing":
                self._send_json(ctrl.update_mac_routing(data))
                return
            if self.path == "/api/mac_rescan_phone":
                self._send_json(ctrl.rescan_and_select_phone_mic())
                return
            if self.path == "/api/volume":
                ctrl.set_volume(int(data.get("volume_pct", 55)))
                self._send_json(ctrl.snapshot())
                return
            if self.path == "/api/input_source":
                ctrl.set_mic_source(str(data.get("source", "auto")))
                self._send_json(ctrl.snapshot())
                return
            if self.path == "/api/forge/sts_mode":
                with ctrl.lock:
                    ctrl.pipeline.custom_sts_enabled = bool(data.get("enabled", False))
                    ctrl.pipeline.sts_fifo.clear()
                self._send_json(ctrl.snapshot())
                return
            if self.path == "/api/record/start":
                ctrl.start_recording()
                self._send_json({"ok": True})
                return
            if self.path == "/api/audition/start":
                ctrl.start_audition_capture()
                self._send_json({"ok": True})
                return
            if self.path == "/api/audition/play":
                res = ctrl.play_audition_through_active_slot(stop_record=bool(data.get("stop_record", True)))
                self._send_json(res, 200 if res.get("ok") else 400)
                return
            if self.path == "/api/reload_pth":
                try:
                    res = ctrl.reload_pth_slots(
                        slot_id=str(data.get("slot_id", "")).strip(),
                        pth_path=str(data.get("pth_path", "")).strip(),
                        target_f0_hz=float(data.get("target_f0_hz", 0.0) or 0.0),
                    )
                    self._send_json(res)
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, 500)
                return
            if self.path == "/api/reload_rknn":
                try:
                    res = ctrl.reload_rknn_slot(
                        slot_id=str(data["slot_id"]).strip(),
                        rknn_path=str(data["rknn_path"]).strip(),
                        model_sr=int(data.get("model_sr", 32000)),
                        enable_neural=bool(data.get("enable_neural", True)),
                        display_name=str(data.get("display_name", "")).strip(),
                    )
                    self._send_json(res)
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, 500)
                return
            if self.path == "/api/forge/design":
                try:
                    raw_prompt = str(data.get("prompt", "")).strip()
                    target_gender = str(data.get("target_gender", "male")).strip()
                    style_key = str(data.get("style_key", "")).strip()
                    use_rec = bool(data.get("use_recording", False))
                    preshift_arg = str(data.get("preshift", "auto"))
                    strength = float(data.get("prompt_strength", 0.48))
                    preview_text = str(data.get("preview_text", "")).strip()

                    wav_bytes: Optional[bytes] = None
                    dur = 0.0
                    preshift_st = 0.0
                    if use_rec:
                        wav_bytes, dur = ctrl.stop_recording_wav_16k()
                        preshift_st = ctrl.resolve_preshift_semitones(preshift_arg, target_gender)

                    res = design_voice_previews(
                        voice_description=raw_prompt,
                        target_gender=target_gender,
                        style_key=style_key,
                        reference_wav_bytes=wav_bytes,
                        preshift_semitones=preshift_st,
                        prompt_strength=strength,
                        preview_text=preview_text,
                        prefer_zh=True,
                    )
                    self._send_json({"ok": True, "rec_seconds": dur, **res})
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, 500)
                return
            if self.path == "/api/forge/select":
                try:
                    gen_id = str(data["generated_voice_id"])
                    prompt_txt = str(data.get("prompt", "Custom Voice")).strip()
                    target_gender = str(data.get("target_gender", "male")).strip()
                    saved = save_designed_voice(f"Dock-{int(time.time())}", prompt_txt, gen_id)
                    vid = saved["voice_id"]
                    res = ctrl.mount_elevenlabs_voice(vid, prompt_txt, target_gender)
                    self._send_json(res)
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, 500)
                return
            if self.path == "/api/forge/mount_existing":
                try:
                    vid = str(data["voice_id"]).strip()
                    vname = str(data.get("name", "ElevenLabs")).strip()
                    target_gender = str(data.get("target_gender", "male")).strip()
                    res = ctrl.mount_elevenlabs_voice(vid, vname, target_gender)
                    self._send_json(res)
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, 500)
                return
            if self.path == "/api/forge/clone_upload":
                try:
                    vname = str(data.get("name", "DockClone")).strip()
                    fname = str(data.get("filename", "sample.wav")).strip()
                    mtype = str(data.get("mime_type", "audio/wav")).strip()
                    raw_audio = base64.b64decode(str(data["audio_base64"]))
                    target_gender = str(data.get("target_gender", "creature")).strip()
                    cloned = clone_voice_ivc(
                        voice_name=vname,
                        audio_bytes=raw_audio,
                        filename=fname,
                        mime_type=mtype,
                        description=f"Cloned via Khadas AI Voice Dock ({vname})",
                    )
                    vid = cloned["voice_id"]
                    res = ctrl.mount_elevenlabs_voice(vid, vname, target_gender)
                    self._send_json(res)
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, 500)
                return
            self._send_json({"error": "not_found"}, 404)

        def log_message(self, fmt: str, *args: Any) -> None:
            return

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1" if sys.platform == "darwin" else "0.0.0.0")
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()
    ctrl = DockStateController()
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(ctrl))
    print(f"[khadas-voice-dock] Touch & Phone Companion UI listening on http://{args.host}:{args.port}")
    srv.serve_forever()


if __name__ == "__main__":
    main()
