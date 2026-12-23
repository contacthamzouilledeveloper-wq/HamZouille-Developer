#!/usr/bin/env python3
"""
NeuralBooster Module 2 - Encodeur hors-ligne Neural Texture Compression (NTC)
Entraine une grille latente quantifiee INT8 (QAT) + un MLP decodeur partage FP16
et exporte le fichier binaire .nbtc strictement compatible avec NtcFormat.hpp,
NtcDecoder.cu et NtcDecoder.hlsl.

Dependances :
    pip install torch numpy pillow
Usage :
    python ntc_encoder.py encode texture.png texture.nbtc --downscale 4 --steps 1200
    python ntc_encoder.py decode texture.nbtc reconstructed.png
"""

import argparse
import math
import struct
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

NBTC_MAGIC = 0x4354424E  # "NBTC"
NBTC_VERSION = 1
LATENT_CHANNELS = 8
POS_ENC_DIM = 4
INPUT_DIM = LATENT_CHANNELS + POS_ENC_DIM  # 12
HIDDEN_DIM = 32
OUTPUT_DIM = 4
HEADER_FMT = "<IIIIIIIIIIfIQII"  # 64 octets exacts (#pragma pack(push,1))


class StraightThroughInt8Quant(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        s = torch.clamp(scale, min=1e-6)
        q = torch.clamp(torch.round(x / s), -127.0, 127.0)
        return q * s

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output, None


def ste_quant_int8(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return StraightThroughInt8Quant.apply(x, scale)


class NtcAutoEncoder(nn.Module):
    def __init__(self, width: int, height: int, downscale: int):
        super().__init__()
        self.width = width
        self.height = height
        self.downscale = downscale
        self.latent_w = math.ceil(width / downscale)
        self.latent_h = math.ceil(height / downscale)

        self.latents = nn.Parameter(
            torch.randn(1, LATENT_CHANNELS, self.latent_h, self.latent_w) * 0.25
        )
        self.fc1 = nn.Linear(INPUT_DIM, HIDDEN_DIM)
        self.fc2 = nn.Linear(HIDDEN_DIM, HIDDEN_DIM)
        self.fc3 = nn.Linear(HIDDEN_DIM, OUTPUT_DIM)

    def current_scale(self) -> torch.Tensor:
        with torch.no_grad():
            max_abs = self.latents.abs().max().clamp(min=1e-4)
        return max_abs / 127.0

    def sample_latents(self, coords_uv: torch.Tensor, quantize: bool = True) -> torch.Tensor:
        # Alignement exact avec SampleLatentBilinear CUDA/HLSL :
        # grid_sample align_corners=False mappe (x+0.5)/W -> centre du pixel
        grid = coords_uv * 2.0 - 1.0  # [1, H, W, 2]
        lat = self.latents
        if quantize:
            scale = self.current_scale()
            lat = ste_quant_int8(lat, scale)
        sampled = F.grid_sample(lat, grid, mode="bilinear", padding_mode="border", align_corners=False)
        return sampled.squeeze(0).permute(1, 2, 0)  # [H, W, C]

    def decode(self, latent_vec: torch.Tensor, pos_enc: torch.Tensor) -> torch.Tensor:
        x = torch.cat([latent_vec, pos_enc], dim=-1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return torch.sigmoid(self.fc3(x))


def build_coord_tensors(width: int, height: int, downscale: int, device: torch.device):
    xs = torch.arange(width, device=device, dtype=torch.float32)
    ys = torch.arange(height, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")

    u = (xx + 0.5) / float(width)
    v = (yy + 0.5) / float(height)
    coords_uv = torch.stack([u, v], dim=-1).unsqueeze(0)  # [1, H, W, 2]

    fx = (xx % downscale) / float(downscale)
    fy = (yy % downscale) / float(downscale)
    two_pi = 2.0 * math.pi
    pos_enc = torch.stack(
        [
            torch.sin(two_pi * fx),
            torch.cos(two_pi * fx),
            torch.sin(two_pi * fy),
            torch.cos(two_pi * fy),
        ],
        dim=-1,
    )
    return coords_uv, pos_enc


def pack_weights_fp16(model: NtcAutoEncoder) -> bytes:
    parts = [
        model.fc1.weight.detach().cpu().to(torch.float16).contiguous().numpy().ravel(),
        model.fc1.bias.detach().cpu().to(torch.float16).contiguous().numpy().ravel(),
        model.fc2.weight.detach().cpu().to(torch.float16).contiguous().numpy().ravel(),
        model.fc2.bias.detach().cpu().to(torch.float16).contiguous().numpy().ravel(),
        model.fc3.weight.detach().cpu().to(torch.float16).contiguous().numpy().ravel(),
        model.fc3.bias.detach().cpu().to(torch.float16).contiguous().numpy().ravel(),
    ]
    arr = np.concatenate(parts, axis=0)
    assert arr.size == 1604, f"Attendu 1604 poids FP16, obtenu {arr.size}"
    return arr.astype("<f2").tobytes()


def encode_image(input_path: Path, output_path: Path, downscale: int, steps: int, lr: float):
    if downscale not in (2, 4):
        raise ValueError("--downscale doit valoir 2 ou 4.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    img = Image.open(input_path).convert("RGBA")
    width, height = img.size
    target = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).to(device)  # [H, W, 4]

    model = NtcAutoEncoder(width, height, downscale).to(device)
    coords_uv, pos_enc = build_coord_tensors(width, height, downscale, device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=lr * 0.05)

    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        use_qat = step > int(steps * 0.25)
        lat_sampled = model.sample_latents(coords_uv, quantize=use_qat)
        pred = model.decode(lat_sampled, pos_enc)
        loss = F.mse_loss(pred, target) + 0.05 * F.l1_loss(pred, target)
        loss.backward()
        optimizer.step()
        scheduler.step()

        if step == 1 or step % max(steps // 6, 1) == 0 or step == steps:
            mse = F.mse_loss(pred, target).item()
            psnr = -10.0 * math.log10(max(mse, 1e-10))
            print(f"[{step:4d}/{steps}] loss={loss.item():.6f}  PSNR={psnr:.2f} dB")

    with torch.no_grad():
        scale = float(model.current_scale().item())
        lat_hwc = model.latents.squeeze(0).permute(1, 2, 0).cpu().numpy()
        lat_q = np.clip(np.round(lat_hwc / max(scale, 1e-6)), -127, 127).astype(np.int8)
        lat_bytes = lat_q.tobytes()
        weights_bytes = pack_weights_fp16(model)

    payload = weights_bytes + lat_bytes
    crc32 = zlib.crc32(payload) & 0xFFFFFFFF

    header = struct.pack(
        HEADER_FMT,
        NBTC_MAGIC,
        NBTC_VERSION,
        width,
        height,
        downscale,
        model.latent_w,
        model.latent_h,
        LATENT_CHANNELS,
        HIDDEN_DIM,
        OUTPUT_DIM,
        scale,
        len(weights_bytes),
        len(lat_bytes),
        crc32,
        0,
    )
    assert len(header) == 64

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        f.write(header)
        f.write(payload)

    raw_size = width * height * 4
    total_size = len(header) + len(payload)
    savings = (1.0 - total_size / raw_size) * 100.0
    print(f"[OK] {output_path} : {total_size / 1024:.1f} Ko vs {raw_size / 1024:.1f} Ko brut (reduction {savings:.2f}%)")


def decode_nbtc_to_png(input_path: Path, output_path: Path):
    with open(input_path, "rb") as f:
        header_raw = f.read(64)
        payload = f.read()

    (
        magic,
        ver,
        width,
        height,
        downscale,
        lw,
        lh,
        lat_c,
        hidden_dim,
        out_c,
        scale,
        weights_bytes,
        latent_bytes,
        crc_expected,
        _,
    ) = struct.unpack(HEADER_FMT, header_raw)

    assert magic == NBTC_MAGIC and ver == NBTC_VERSION, "Fichier .nbtc invalide."
    assert (zlib.crc32(payload) & 0xFFFFFFFF) == crc_expected, "CRC32 corrompu."

    w_flat = np.frombuffer(payload[:weights_bytes], dtype="<f2").astype(np.float32)
    lat_q = np.frombuffer(payload[weights_bytes : weights_bytes + latent_bytes], dtype=np.int8)
    lat_f = lat_q.reshape(1, lh, lw, lat_c).astype(np.float32) * scale

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = NtcAutoEncoder(width, height, downscale).to(device)
    with torch.no_grad():
        off = 0
        for p in (model.fc1.weight, model.fc1.bias, model.fc2.weight, model.fc2.bias, model.fc3.weight, model.fc3.bias):
            n = p.numel()
            p.copy_(torch.from_numpy(w_flat[off : off + n].reshape(p.shape)).to(device))
            off += n
        model.latents.copy_(torch.from_numpy(lat_f).permute(0, 3, 1, 2).to(device))

        coords_uv, pos_enc = build_coord_tensors(width, height, downscale, device)
        sampled = model.sample_latents(coords_uv, quantize=False)
        pred = model.decode(sampled, pos_enc).cpu().numpy()

    rgba = np.clip(pred * 255.0 + 0.5, 0, 255).astype(np.uint8)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba, mode="RGBA").save(output_path)
    print(f"[OK] Image reconstruite ecrite dans {output_path} ({width}x{height})")


def main():
    parser = argparse.ArgumentParser(description="Encodeur/Decodeur hors-ligne NeuralBooster NTC (.nbtc)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    enc = sub.add_parser("encode", help="Compresser une image RGBA vers .nbtc")
    enc.add_argument("input", type=Path)
    enc.add_argument("output", type=Path)
    enc.add_argument("--downscale", type=int, default=4, choices=(2, 4))
    enc.add_argument("--steps", type=int, default=1200)
    enc.add_argument("--lr", type=float, default=0.015)

    dec = sub.add_parser("decode", help="Reconstruire un PNG de controle depuis .nbtc")
    dec.add_argument("input", type=Path)
    dec.add_argument("output", type=Path)

    args = parser.parse_args()
    if args.cmd == "encode":
        encode_image(args.input, args.output, args.downscale, args.steps, args.lr)
    else:
        decode_nbtc_to_png(args.input, args.output)


if __name__ == "__main__":
    main()
