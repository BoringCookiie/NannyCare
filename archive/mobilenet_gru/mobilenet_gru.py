"""MobileNetV3-Small (extracteur spatial par frame) + GRU (dynamique temporelle), multi-taches."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


class MobileNetV3GRU(nn.Module):
    def __init__(self, in_channels=1, hidden_size=128, num_layers=1, dropout=0.0, bidirectional=False,
                 pretrained=False, num_motion_classes=2, resp_rate_range=(12.0, 90.0), freeze_backbone=False):
        super().__init__()
        w = torchvision.models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        base = torchvision.models.mobilenet_v3_small(weights=w)
        self.backbone = base.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        feat_dim = 576
        if in_channels != 3:  # adaptation de la 1re convolution (IR 1 canal, RGB+IR 4 canaux)
            old = self.backbone[0][0]
            new = nn.Conv2d(in_channels, old.out_channels, old.kernel_size, old.stride, old.padding, bias=False)
            with torch.no_grad():
                new.weight.copy_(old.weight.mean(dim=1, keepdim=True).repeat(1, in_channels, 1, 1) * 3.0 / in_channels)
            self.backbone[0][0] = new
        self.gru = nn.GRU(feat_dim, hidden_size, num_layers=num_layers, batch_first=True,
                          dropout=dropout if num_layers > 1 else 0.0, bidirectional=bidirectional)
        out_dim = hidden_size * (2 if bidirectional else 1)
        self.drop = nn.Dropout(dropout)
        self.motion_head = nn.Linear(out_dim, num_motion_classes)
        self.dynamics_head = nn.Linear(out_dim, 3)
        self.rate_head = nn.Linear(out_dim, 1)
        self.activity_head = nn.Linear(out_dim, 1)
        self.wave_head = nn.Linear(out_dim, 1)
        self.register_buffer("rate_min", torch.tensor(float(resp_rate_range[0])))
        self.register_buffer("rate_max", torch.tensor(float(resp_rate_range[1])))
        self.register_buffer("dyn_mean", torch.zeros(3))
        self.register_buffer("dyn_std", torch.ones(3))
        if freeze_backbone:
            self.set_backbone_trainable(False)

    def set_backbone_trainable(self, flag: bool):
        for p in self.backbone.parameters():
            p.requires_grad = flag

    def unfreeze_last_blocks(self, n: int):
        self.set_backbone_trainable(False)
        for blk in list(self.backbone.children())[-n:]:
            for p in blk.parameters():
                p.requires_grad = True

    def set_dynamics_stats(self, mean, std):
        self.dyn_mean.copy_(torch.as_tensor(mean))
        self.dyn_std.copy_(torch.as_tensor(std))

    def forward(self, x):
        B, T, C, H, W = x.shape
        f = self.pool(self.backbone(x.reshape(B * T, C, H, W))).flatten(1).view(B, T, -1)
        seq, _ = self.gru(f)
        g = self.drop(seq.mean(dim=1))
        rate = self.rate_min + (self.rate_max - self.rate_min) * torch.sigmoid(self.rate_head(g).squeeze(-1))
        return {
            "motion_logits": self.motion_head(g),
            "motion_dynamics": self.dynamics_head(g) * self.dyn_std + self.dyn_mean,
            "resp_rate_bpm": rate,
            "resp_activity_logit": self.activity_head(g).squeeze(-1),
            "resp_waveform": self.wave_head(seq).squeeze(-1),
        }


class ExportableMobileNetV3GRU(nn.Module):
    """Wrapper a sorties en tuple (TorchScript / ONNX)."""

    def __init__(self, model: MobileNetV3GRU):
        super().__init__()
        self.model = model

    def forward(self, x):
        o = self.model(x)
        return (o["motion_logits"], o["motion_dynamics"], o["resp_rate_bpm"],
                o["resp_activity_logit"], o["resp_waveform"])


OUTPUT_NAMES = ("motion_logits", "motion_dynamics", "resp_rate_bpm", "resp_activity_logit", "resp_waveform")


class MultiTaskLoss(nn.Module):
    def __init__(self, weights: dict | None = None):
        super().__init__()
        self.w = {"motion": 1.0, "dynamics": 1.0, "rate": 1.0, "activity": 1.0, "wave": 1.0, **(weights or {})}

    def forward(self, out: dict, tgt: dict, dyn_std: torch.Tensor):
        l_motion = F.cross_entropy(out["motion_logits"], tgt["motion_label"])
        l_dyn = F.smooth_l1_loss(out["motion_dynamics"] / dyn_std, tgt["motion_dynamics"] / dyn_std)
        valid = tgt["resp_rate_valid"]
        per = F.smooth_l1_loss(out["resp_rate_bpm"] / 10.0, tgt["resp_rate_bpm"] / 10.0, reduction="none")
        l_rate = (per * valid).sum() / valid.sum().clamp(min=1.0)
        l_act = F.binary_cross_entropy_with_logits(out["resp_activity_logit"], tgt["resp_activity"])
        l_wave = F.smooth_l1_loss(out["resp_waveform"], tgt["resp_signal"])
        total = (self.w["motion"] * l_motion + self.w["dynamics"] * l_dyn + self.w["rate"] * l_rate
                 + self.w["activity"] * l_act + self.w["wave"] * l_wave)
        parts = {"motion": l_motion.item(), "dynamics": l_dyn.item(), "rate": l_rate.item(),
                 "activity": l_act.item(), "wave": l_wave.item()}
        return total, parts
