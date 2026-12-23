#!/usr/bin/env python3
"""
NeuralBooster Module 3 - Export ONNX (opset 17) du moteur de rendu neuronal
conditionne par Color Buffer + Z-Buffer/Normales 3D + Frame temporelle N-1.

Contrat I/O strictement aligne avec TensorRtEngine.cpp :
  - current_color  : [1, 3, H, W] FP16  ([-1, 1])
  - depth_normals  : [1, 4, H, W] FP16  (linDepth + nx, ny, nz)
  - prev_neural    : [1, 3, H, W] FP16  ([-1, 1])
  - enhanced_color : [1, 3, H, W] FP16  ([-1, 1])

Ce reseau sert d'architecture de base temps reel (< 2-3 ms en TensorRT FP16 720p)
entrainable sur vos paires (rendu jeu -> cible photoréaliste / Path Tracing).

Dependances :
    pip install torch onnx
Usage :
    python export_neural_rt_onnx.py --out neural_rt_fp16.onnx --checkpoint weights.pt
    # Puis compilation TensorRT Windows :
    NeuralTrtBuilder.exe neural_rt_fp16.onnx neural_rt_fp16.engine --fp16
"""

import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthGuidedResBlock(nn.Module):
    """Bloc residuel conditionne par les caracteristiques geometriques (Depth + Normales)."""

    def __init__(self, channels: int, cond_channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(4, channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(4, channels)
        # Modulation SPADE legere pilotee par la geometrie 3D (AO, reflets, ombres de contact)
        self.cond_gamma = nn.Conv2d(cond_channels, channels, 1)
        self.cond_beta = nn.Conv2d(cond_channels, channels, 1)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.norm1(self.conv1(x))
        gamma = self.cond_gamma(cond)
        beta = self.cond_beta(cond)
        h = F.silu(h * (1.0 + gamma) + beta)
        h = self.norm2(self.conv2(h))
        return F.silu(x + h)


class NeuralRayTracingUNet(nn.Module):
    """
    Mini U-Net recurrent optimise Tensor Cores FP16/INT8 pour le re-eclairage
    (GI, occlusion ambiante, reflets, affinement) avec connexion residuelle vers current_color.
    """

    def __init__(self, base_ch: int = 32):
        super().__init__()
        # Encodeur de conditionnement (Depth + Normales 3D)
        self.cond_s1 = nn.Sequential(nn.Conv2d(4, 16, 3, padding=1), nn.SiLU())
        self.cond_s2 = nn.Sequential(nn.Conv2d(16, 24, 3, stride=2, padding=1), nn.SiLU())
        self.cond_s3 = nn.Sequential(nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.SiLU())

        # Encodeur image (current_color[3] + prev_neural[3] = 6 canaux)
        self.stem = nn.Sequential(nn.Conv2d(6, base_ch, 3, padding=1), nn.SiLU())
        self.enc1 = DepthGuidedResBlock(base_ch, 16)
        self.down1 = nn.Conv2d(base_ch, base_ch * 2, 3, stride=2, padding=1)

        self.enc2 = DepthGuidedResBlock(base_ch * 2, 24)
        self.down2 = nn.Conv2d(base_ch * 2, base_ch * 4, 3, stride=2, padding=1)

        self.bottleneck = DepthGuidedResBlock(base_ch * 4, 32)

        self.up2 = nn.Conv2d(base_ch * 4 + base_ch * 2, base_ch * 2, 3, padding=1)
        self.dec2 = DepthGuidedResBlock(base_ch * 2, 24)

        self.up1 = nn.Conv2d(base_ch * 2 + base_ch, base_ch, 3, padding=1)
        self.dec1 = DepthGuidedResBlock(base_ch, 16)

        # Prediction de residu photoréaliste ajoute a current_color
        self.head = nn.Conv2d(base_ch, 3, 3, padding=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(
        self,
        current_color: torch.Tensor,
        depth_normals: torch.Tensor,
        prev_neural: torch.Tensor,
    ) -> torch.Tensor:
        c1 = self.cond_s1(depth_normals)
        c2 = self.cond_s2(c1)
        c3 = self.cond_s3(c2)

        x0 = self.stem(torch.cat([current_color, prev_neural], dim=1))
        e1 = self.enc1(x0, c1)
        e2 = self.enc2(F.silu(self.down1(e1)), c2)

        b = self.bottleneck(F.silu(self.down2(e2)), c3)

        u2 = F.interpolate(b, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(F.silu(self.up2(torch.cat([u2, e2], dim=1))), c2)

        u1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(F.silu(self.up1(torch.cat([u1, e1], dim=1))), c1)

        residual = torch.tanh(self.head(d1))
        return torch.clamp(current_color + residual, -1.0, 1.0)


def main():
    parser = argparse.ArgumentParser(description="Export ONNX du reseau NeuralBooster Module 3")
    parser.add_argument("--out", type=Path, default=Path("neural_rt_fp16.onnx"))
    parser.add_argument("--checkpoint", type=Path, default=None, help="Poids PyTorch (.pt) entraines")
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--base-ch", type=int, default=32)
    parser.add_argument("--fp32", action="store_true", help="Exporter les tenseurs I/O en FP32")
    args = parser.parse_args()

    dtype = torch.float32 if args.fp32 else torch.float16
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = NeuralRayTracingUNet(base_ch=args.base_ch).to(device=device)
    if args.checkpoint is not None:
        state = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(state)
        print(f"[OK] Poids charges depuis {args.checkpoint}")
    else:
        print("[INFO] Aucun checkpoint fourni : export de l'architecture initialisee (residu nul = identite).")

    model.eval()
    model = model.to(dtype=dtype)

    dummy_color = torch.zeros(1, 3, args.height, args.width, device=device, dtype=dtype)
    dummy_depth = torch.zeros(1, 4, args.height, args.width, device=device, dtype=dtype)
    dummy_prev = torch.zeros(1, 3, args.height, args.width, device=device, dtype=dtype)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        (dummy_color, dummy_depth, dummy_prev),
        str(args.out),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["current_color", "depth_normals", "prev_neural"],
        output_names=["enhanced_color"],
        dynamic_axes={
            "current_color": {2: "height", 3: "width"},
            "depth_normals": {2: "height", 3: "width"},
            "prev_neural": {2: "height", 3: "width"},
            "enhanced_color": {2: "height", 3: "width"},
        },
    )
    print(f"[OK] Graphe ONNX exporte : {args.out} ({'FP32' if args.fp32 else 'FP16'}, opset 17)")


if __name__ == "__main__":
    main()
