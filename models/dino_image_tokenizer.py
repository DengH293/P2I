from __future__ import annotations

import os

from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn


DEFAULT_DINO_MODEL_NAME = "vit_small_patch14_dinov2.lvd142m"
DEFAULT_DINO_CHECKPOINT = Path(os.environ.get("P2I_DINO_CHECKPOINT_PATH", "checkpoints/dinov2_vits14.bin"))


class DINOImageTokenizer(nn.Module):
    def __init__(
        self,
        out_dim: int,
        in_channels: int = 3,
        model_name: str = DEFAULT_DINO_MODEL_NAME,
        pretrained: bool = True,
        checkpoint_path: str | Path | None = None,
        add_2d_pos: bool = True,
        freeze_backbone: bool = False,
        trainable_blocks: int = -1,
    ):
        super().__init__()

        if int(in_channels) < 3:
            raise ValueError(f"DINOImageTokenizer expects at least 3 channels, got {in_channels}")

        try:
            import timm
        except ImportError as exc:
            raise ImportError(
                "DINOImageTokenizer requires timm. Please install timm before using a DINO backbone."
            ) from exc

        self.in_channels = int(in_channels)
        self.out_dim = int(out_dim)
        self.model_name = str(model_name)
        self.add_2d_pos = bool(add_2d_pos)
        self.trainable_blocks = int(trainable_blocks)
        if self.trainable_blocks < -1:
            raise ValueError('trainable_blocks must be -1 (all), 0 (frozen), or a positive block count.')
        if freeze_backbone and self.trainable_blocks > 0:
            raise ValueError('freeze_backbone=True conflicts with a positive trainable_blocks count.')
        self.freeze_backbone = bool(freeze_backbone) or self.trainable_blocks == 0


        pretrained_cfg_overlay = None
        resolved_checkpoint = Path(checkpoint_path) if checkpoint_path else DEFAULT_DINO_CHECKPOINT
        self.checkpoint_path = resolved_checkpoint
        if pretrained:
            if not resolved_checkpoint.is_file():
                raise FileNotFoundError(
                    f"DINO checkpoint not found: {resolved_checkpoint}. "
                    "Please place the checkpoint at the configured path or pass --dino_checkpoint."
                )
            pretrained_cfg_overlay = {"file": str(resolved_checkpoint)}

        self.backbone = timm.create_model(
            self.model_name,
            pretrained=bool(pretrained),
            num_classes=0,
            global_pool="",
            dynamic_img_size=True,
            pretrained_cfg_overlay=pretrained_cfg_overlay,
        )

        self.patch_size = self._resolve_patch_size(self.backbone)
        self.embed_dim = self._resolve_embed_dim(self.backbone)
        self.proj = nn.Identity() if self.embed_dim == self.out_dim else nn.Linear(self.embed_dim, self.out_dim)

        if self.add_2d_pos:
            self.pos_mlp = nn.Sequential(
                nn.Linear(2, self.out_dim),
                nn.GELU(),
                nn.Linear(self.out_dim, self.out_dim),
            )
        else:
            self.pos_mlp = None

        if self.trainable_blocks > len(self.backbone.blocks):
            raise ValueError(f'trainable_blocks={self.trainable_blocks} exceeds the {len(self.backbone.blocks)} DINO blocks.')
        if self.freeze_backbone or self.trainable_blocks > 0:
            self.backbone.requires_grad_(False)
            if not self.freeze_backbone:
                for block in self.backbone.blocks[-self.trainable_blocks:]:
                    block.requires_grad_(True)
                self.backbone.norm.requires_grad_(True)
        self.train(self.training)

    @staticmethod
    def _resolve_patch_size(backbone: nn.Module) -> Tuple[int, int]:
        patch_embed = getattr(backbone, "patch_embed", None)
        patch_size = getattr(patch_embed, "patch_size", None)
        if patch_size is None:
            return (14, 14)
        if isinstance(patch_size, tuple):
            return (int(patch_size[0]), int(patch_size[1]))
        return (int(patch_size), int(patch_size))

    @staticmethod
    def _resolve_embed_dim(backbone: nn.Module) -> int:
        for attr in ("num_features", "embed_dim"):
            value = getattr(backbone, attr, None)
            if value is not None:
                return int(value)
        raise ValueError("Unable to infer DINO backbone embedding dimension.")

    @staticmethod
    def _build_2d_grid(B: int, H: int, W: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        ys = torch.linspace(-1.0, 1.0, steps=H, device=device, dtype=dtype)
        xs = torch.linspace(-1.0, 1.0, steps=W, device=device, dtype=dtype)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        return torch.stack([xx, yy], dim=-1).view(1, H * W, 2).repeat(B, 1, 1)


    def _extract_patch_tokens(self, img_rgb: torch.Tensor) -> torch.Tensor:
        feats = self.backbone.forward_features(img_rgb)
        if isinstance(feats, (tuple, list)):
            feats = feats[0]
        if isinstance(feats, dict):
            for key in ("x_norm_patchtokens", "patch_tokens", "x_prenorm", "x"):
                if key in feats:
                    feats = feats[key]
                    break
            else:
                raise ValueError(f"Unsupported DINO feature dict keys: {sorted(feats.keys())}")
        if feats.dim() != 3:
            raise ValueError(f"Expected DINO patch tokens [B, N, C], got shape={tuple(feats.shape)}")

        _, N, _ = feats.shape
        patch_h, patch_w = self.patch_size
        H = img_rgb.shape[-2] // patch_h
        W = img_rgb.shape[-1] // patch_w
        if N == H * W:
            return feats
        if N == H * W + 1:
            return feats[:, 1:, :]
        if N > H * W:
            return feats[:, -H * W:, :]
        raise ValueError(
            f"Unable to align DINO tokens with patch grid: tokens={N}, expected grid={H}x{W}={H * W}"
        )

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        elif self.trainable_blocks > 0:
            # Frozen embedding and prefix blocks keep their evaluation behavior.
            self.backbone.eval()
            for block in self.backbone.blocks[-self.trainable_blocks:]:
                block.train(mode)
            self.backbone.norm.train(mode)
        return self

    def forward(self, img: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int], torch.Tensor]:
        if img.dim() != 4:
            raise ValueError(f"img must be 4D, got shape={tuple(img.shape)}")

        if img.shape[-1] == self.in_channels:
            img = img.permute(0, 3, 1, 2).contiguous()
        elif img.shape[1] == self.in_channels:
            img = img.contiguous()
        else:
            raise ValueError(
                f"Cannot infer image layout. Expected channels={self.in_channels}, got shape={tuple(img.shape)}"
            )

        patch_h, patch_w = self.patch_size
        if img.shape[-2] % patch_h != 0 or img.shape[-1] % patch_w != 0:
            raise ValueError(
                f"Input image size {tuple(img.shape[-2:])} is not divisible by DINO patch size {self.patch_size}"
            )

        img_rgb = img[:, :3, :, :].contiguous()
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.freeze_backbone):
            tokens = self._extract_patch_tokens(img_rgb)

        H = img_rgb.shape[-2] // patch_h
        W = img_rgb.shape[-1] // patch_w
        if tokens.shape[1] != H * W:
            raise ValueError(f"DINO patch token count mismatch: got {tokens.shape[1]}, expected {H * W}")

        tokens = self.proj(tokens)
        pos_2d = self._build_2d_grid(img.shape[0], H, W, img.device, tokens.dtype)

        if self.add_2d_pos:
            pos_feat = self.pos_mlp(pos_2d)
            tokens = tokens + pos_feat

        return tokens, (H, W), pos_2d
