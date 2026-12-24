"""Export an Applio 32kHz RVC v2 checkpoint (.pth) to static T=16 ONNX and compile .fp16.rknn on Khadas Edge2.

Strips dynamic RandomNormalLike/RandomUniform and internal m_source sine generation so that
librknnrt 2.5.0 on RK3588 compiles cleanly with output dimension 5120 (< 8191 hardware limit).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import torch

APPLIO_DIR = Path("/Users/eranthe/Documents/audio/local-vc-bench/rvc-lab/Applio")
if str(APPLIO_DIR) not in sys.path:
    sys.path.insert(0, str(APPLIO_DIR))

from rvc.lib.algorithm.normalization import LayerNorm  # noqa: E402
from rvc.lib.algorithm.synthesizers import Synthesizer  # noqa: E402


def _static_layernorm_forward(self: LayerNorm, x: torch.Tensor) -> torch.Tensor:
    x = x.transpose(1, -1)
    x = torch.nn.functional.layer_norm(x, (int(self.gamma.shape[0]),), self.gamma, self.beta, self.eps)
    return x.transpose(1, -1)


LayerNorm.forward = _static_layernorm_forward


class StaticRknnRvcSynthesizer(torch.nn.Module):
    def __init__(self, net_g: Synthesizer, frames: int = 16) -> None:
        super().__init__()
        self.net_g = net_g
        self.register_buffer("phone_lengths", torch.tensor([frames], dtype=torch.long))
        with torch.no_grad():
            g = net_g.emb_g(torch.zeros(1, dtype=torch.long)).unsqueeze(-1)
        self.register_buffer("g", g)

    def forward(
        self,
        phone: torch.Tensor,
        pitch: torch.Tensor,
        har_source: torch.Tensor,
        rnd: torch.Tensor,
    ) -> torch.Tensor:
        m_p, logs_p, x_mask = self.net_g.enc_p(phone, pitch, self.phone_lengths)
        z_p = (m_p + torch.exp(logs_p) * rnd * 0.66666) * x_mask
        z = self.net_g.flow(z_p, x_mask, g=self.g, reverse=True) * x_mask

        dec = self.net_g.dec
        x = dec.conv_pre(z) + dec.cond(self.g)
        for i, (ups, noise_convs) in enumerate(zip(dec.ups, dec.noise_convs)):
            x = torch.nn.functional.leaky_relu(x, dec.lrelu_slope)
            x = ups(x) + noise_convs(har_source)
            xs = None
            for j in range(i * dec.num_kernels, (i + 1) * dec.num_kernels):
                rb = dec.resblocks[j](x)
                xs = rb if xs is None else (xs + rb)
            x = xs / dec.num_kernels
        x = torch.nn.functional.leaky_relu(x)
        return torch.tanh(dec.conv_post(x))


def export_static_onnx(pth_path: Path, onnx_path: Path, frames: int = 16) -> int:
    cpt = torch.load(str(pth_path), map_location="cpu", weights_only=False)
    cfg = list(cpt["config"])
    sr = int(cpt.get("sr", cfg[-1]))
    text_dim = 768 if cpt.get("version", "v2") == "v2" else 256
    vocoder = cpt.get("vocoder", "HiFi-GAN")

    net_g = Synthesizer(
        *cfg,
        use_f0=bool(cpt.get("f0", 1)),
        text_enc_hidden_dim=text_dim,
        vocoder=vocoder,
    )
    net_g.load_state_dict(cpt["weight"], strict=False)
    net_g.eval()
    net_g.remove_weight_norm()

    wrapper = StaticRknnRvcSynthesizer(net_g, frames=frames).eval()
    upp = sr // 100
    phone = torch.randn(1, frames, text_dim, dtype=torch.float32)
    pitch = torch.ones(1, frames, dtype=torch.long) * 120
    har_source = torch.randn(1, 1, frames * upp, dtype=torch.float32) * 0.05
    rnd = torch.randn(1, 192, frames, dtype=torch.float32)

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        (phone, pitch, har_source, rnd),
        str(onnx_path),
        input_names=["phone", "pitch", "har_source", "rnd"],
        output_names=["audio"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    print(f"[export] Saved static ONNX ({sr}Hz, T={frames}, out={frames * upp}): {onnx_path}")
    return sr


def compile_on_khadas(onnx_path: Path, remote_rknn_name: str, host: str = "khadas@172.16.21.180") -> None:
    remote_onnx = f"/tmp/{onnx_path.name}"
    remote_rknn = f"/home/khadas/khadas-voice-dock/models/{remote_rknn_name}"
    subprocess.run(["scp", "-o", "ConnectTimeout=5", str(onnx_path), f"{host}:{remote_onnx}"], check=True)
    py_code = (
        "from rknn.api import RKNN\n"
        "rknn = RKNN(verbose=False)\n"
        "assert rknn.config(target_platform='rk3588') == 0\n"
        f"assert rknn.load_onnx(model='{remote_onnx}') == 0\n"
        "assert rknn.build(do_quantization=False) == 0\n"
        f"assert rknn.export_rknn('{remote_rknn}.tmp') == 0\n"
        "rknn.release()\n"
        "import os\n"
        f"os.replace('{remote_rknn}.tmp', '{remote_rknn}')\n"
        f"os.remove('{remote_onnx}')\n"
        f"print('[khadas-rknn] Compiled -> {remote_rknn}', os.path.getsize('{remote_rknn}'))\n"
    )
    subprocess.run(
        ["ssh", "-o", "ConnectTimeout=5", host, f"~/khadas-voice-dock/.venv/bin/python -c \"{py_code}\""],
        check=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pth", required=True)
    ap.add_argument("--rknn-name", required=True)
    ap.add_argument("--frames", type=int, default=16)
    args = ap.parse_args()

    pth = Path(args.pth)
    onnx_out = Path("/tmp") / (pth.stem + f"_T{args.frames}.onnx")
    export_static_onnx(pth, onnx_out, frames=args.frames)
    compile_on_khadas(onnx_out, args.rknn_name)
    if onnx_out.exists():
        onnx_out.unlink()


if __name__ == "__main__":
    main()
