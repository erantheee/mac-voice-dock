# Mac Voice Dock（Apple Silicon MPS 实时变声控制台）

> 本仓库为独立维护的 **macOS / Apple Silicon 版本**，与 Khadas RK3588 NPU 硬件版（`erantheee/khadas-voice-dock`）相互区分；原 Khadas 版代码完整保留在原仓库，本仓库不做覆盖更新。

## 核心能力（Mac 版新增与适配）

- **Apple Silicon MPS 实时 RVC v2 推理**：`edge/rvc_mps_worker.py`、`edge/rvc_mac_worker.py`
- **CoreAudio 全双工音频链路**：`edge/coreaudio_duplex.py`（低延迟本机麦克风输入 → 扬声器/蓝牙耳机输出）
- **Mac 控制台与前端**：`edge/mac_dock.py`、`edge/mac_dock.html`、`edge/mic.js`、`edge/server.py`
- **情绪引擎与会话记忆**：`edge/emotion_engine.py`、`edge/session_memory.py`
- **一键双击启动**：`启动Mac变声控制台.command`（默认打开 `http://127.0.0.1:8080`）
- **ElevenLabs 捏声与云端锻造**：`cloud/elevenlabs_client.py`
- **模型训练与导出脚本**：`scripts/train_minimax_rvc_pack.py`、`scripts/export_rvc_to_rknn.py`
- **回归测试**：`tests/test_mac_parity.py`、`tests/test_edge_pipeline.py`

## 快速启动

```bash
export PYTORCH_ENABLE_MPS_FALLBACK=1
export OMP_NUM_THREADS=1
python3 scripts/sync_rvc_models.py --repo erantheee/mac-voice-dock
python -m edge.server --host 127.0.0.1 --port 8080
```

或直接在 macOS 中双击 `启动Mac变声控制台.command`。

> 注：`.env` 密钥文件与 `models/` 下大体积 `.pth` / `.onnx` / `.index` 模型权重已通过 `.gitignore` 排除，克隆后请按需放入本地模型权重并配置 `.env`。
