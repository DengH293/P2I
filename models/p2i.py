from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from layers import (
    offset2bincount,
    create_linear_block1d,
    SparseDownsampleEncoder,
    AlternatingTransformer,
    CoordinateHead,
    farthest_point_sampling,
    knn_query,
)

from .dino_image_tokenizer import DINOImageTokenizer
from .point_position import sampled_position_encoding


class P2I(nn.Module):
    def __init__(
        self,
        base_channels: int = 512,
        nhead: int = 8,
        dim_feedforward: int = 512,
        transformer_layers: int = 12,
        dropout: float = 0.1,
        dec_hidden_dim: int = 256,
        use_transformer: bool = True,
        point_voxel_size: float = 0.1 / 150.0,
        fps_n: Optional[int] = 1500,
        img_in_channels: int = 3,
        image_pretrained: bool = True,
        dino_model_name: str = "vit_small_patch14_dinov2.lvd142m",
        dino_checkpoint: str | None = None,
        dino_freeze_backbone: bool = False,
        use_dino_ray_encoding: bool = True,
        dino_ray_encoding_dim: int = 128,
        use_point_abs_encoding: bool = True,
        point_abs_encoding_dim: int = 128,
        point_position_center: str = "input",
        fps_source: str = "sparse",
        dino_trainable_blocks: int = -1,
        point_in_channels: int = 7,
        sparse_downsample_stages: int = 4,
    ):
        super().__init__()
        if point_in_channels not in (4, 7):
            raise ValueError(f"point_in_channels must be 4 or 7, got {point_in_channels}")
        self.point_in_channels = int(point_in_channels)
        if sparse_downsample_stages not in (3, 4):
            raise ValueError(f"sparse_downsample_stages must be 3 or 4, got {sparse_downsample_stages}")
        self.sparse_downsample_stages = int(sparse_downsample_stages)
        self.use_transformer = bool(use_transformer)
        self.fps_n = fps_n if (fps_n is None or fps_n > 0) else None
        if fps_source not in {"sparse", "input"}:
            raise ValueError(f"Unknown FPS source: {fps_source}")
        self.fps_source = fps_source
        self.base_channels = int(base_channels)
        self.img_in_channels = img_in_channels
        self.use_dino_ray_encoding = bool(use_dino_ray_encoding)
        self.use_point_abs_encoding = bool(use_point_abs_encoding)
        self.point_voxel_size = float(point_voxel_size)
        self.dino_ray_encoding_dim = int(dino_ray_encoding_dim)
        self.point_abs_encoding_dim = int(point_abs_encoding_dim)
        if point_position_center not in {"input", "fps"}:
            raise ValueError(f"Unknown point position center: {point_position_center}")
        self.point_position_center = point_position_center

        self.backbone = nn.Sequential(
            create_linear_block1d(self.point_in_channels, 64),
            create_linear_block1d(64, base_channels // 2),
        )

        self.local_geom = SparseDownsampleEncoder(
            in_channels=self.point_in_channels,
            channels=((32, 64, 128, base_channels // 2)
                      if self.sparse_downsample_stages == 3
                      else (16, 32, 64, 128, base_channels // 2)),
            strides=(2,) * self.sparse_downsample_stages,
            voxel_size_in=self.point_voxel_size,
            subm_per_stage=2,
        )

        self.proj_point = nn.Linear(base_channels, base_channels)


        self.image_tokenizer = DINOImageTokenizer(
            out_dim=base_channels,
            in_channels=img_in_channels,
            model_name=dino_model_name,
            pretrained=image_pretrained,
            checkpoint_path=dino_checkpoint,
            add_2d_pos=True,
            freeze_backbone=dino_freeze_backbone,
            trainable_blocks=dino_trainable_blocks,
        )
        if self.use_dino_ray_encoding:
            self.image_ray_proj = nn.Sequential(
                create_linear_block1d(3, 64),
                create_linear_block1d(64, self.dino_ray_encoding_dim),
            )
            self.image_ray_fuse = nn.Sequential(
                create_linear_block1d(base_channels + self.dino_ray_encoding_dim, base_channels),
                create_linear_block1d(base_channels, base_channels, act=False),
            )
        else:
            self.image_ray_proj = None
            self.image_ray_fuse = None

        if self.use_point_abs_encoding:
            self.point_abs_proj = nn.Sequential(
                create_linear_block1d(6, 64),
                create_linear_block1d(64, self.point_abs_encoding_dim),
            )
            self.point_abs_fuse = nn.Linear(base_channels + self.point_abs_encoding_dim, base_channels)
        else:
            self.point_abs_proj = None
            self.point_abs_fuse = None

        if self.use_transformer:
            self.transformer = AlternatingTransformer(
                d_model=base_channels,
                nhead=nhead,
                num_layers=transformer_layers,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
            )
        else:
            self.transformer = None

        self.head = CoordinateHead(in_channels=base_channels, hidden_dim=dec_hidden_dim)

    @staticmethod
    @torch.no_grad()
    def _build_new_offset_fixed(offset: torch.Tensor, n_sample: int) -> torch.Tensor:
        device = offset.device
        cnt = torch.diff(torch.cat([torch.zeros(1, device=device, dtype=offset.dtype), offset]))
        m = torch.clamp(cnt, max=int(n_sample))
        return torch.cumsum(m, dim=0).long()

    @staticmethod
    @torch.no_grad()
    def _build_no_fps_offset(offset: torch.Tensor) -> torch.Tensor:
        return offset.long()

    def encode_point_backbone(
        self,
        pc_xyz: torch.Tensor,
        pc_feat: torch.Tensor,
        offset: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        feat_vox, point_xyz, point_input_idx, point_offset = self.local_geom(pc_xyz, pc_feat, offset)
        point_input_idx = point_input_idx.long().contiguous()
        point_offset = point_offset.long().contiguous()

        point_input_feat = pc_feat.index_select(0, point_input_idx).contiguous()
        point_local_feat = self.backbone(point_input_feat)
        point_tokens = self.proj_point(torch.cat([feat_vox, point_local_feat], dim=-1))

        return {
            "point_tokens": point_tokens,
            "point_xyz": point_xyz.contiguous(),
            "point_input_idx": point_input_idx,
            "point_offset": point_offset,
        }

    def downsample_point_tokens(
        self,
        point_tokens: torch.Tensor,
        point_xyz: torch.Tensor,
        point_input_idx: torch.Tensor,
        point_offset: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        if self.fps_n is None:
            return {
                "point_tokens": point_tokens,
                "P_ds": point_xyz,
                "idx_ds": point_input_idx,
                "offset_ds": self._build_no_fps_offset(point_offset),
            }

        offset_ds = self._build_new_offset_fixed(point_offset, self.fps_n)
        sample_idx_local = farthest_point_sampling(
            point_xyz.contiguous(),
            point_offset.contiguous(),
            offset_ds.contiguous(),
        ).long()

        return {
            "point_tokens": point_tokens.index_select(0, sample_idx_local).contiguous(),
            "P_ds": point_xyz.index_select(0, sample_idx_local).contiguous(),
            "idx_ds": point_input_idx.index_select(0, sample_idx_local).contiguous(),
            "offset_ds": offset_ds,
        }

    def encode_input_fps_tokens(
        self,
        pc_xyz: torch.Tensor,
        pc_feat: torch.Tensor,
        offset: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Sample encoder-input points and query their nearest sparse features."""
        feat_vox, voxel_xyz, _, voxel_offset = self.local_geom(pc_xyz, pc_feat, offset)
        if self.fps_n is None:
            offset_ds = self._build_no_fps_offset(offset)
            idx_ds = torch.arange(pc_xyz.shape[0], device=pc_xyz.device)
        else:
            offset_ds = self._build_new_offset_fixed(offset, self.fps_n)
            idx_ds = farthest_point_sampling(
                pc_xyz.contiguous(), offset.contiguous(), offset_ds.contiguous(),
            ).long()
        sampled_xyz = pc_xyz.index_select(0, idx_ds).contiguous()
        nearest_idx, _ = knn_query(
            1, voxel_xyz.contiguous(), voxel_offset.contiguous(),
            sampled_xyz, offset_ds.contiguous(),
        )
        nearest_idx = nearest_idx[:, 0].long()
        # Local attributes and supervision belong to the sampled input point;
        # only the sparse geometry feature is borrowed from its nearest voxel.
        local_feat = self.backbone(pc_feat.index_select(0, idx_ds).contiguous())
        point_tokens = self.proj_point(torch.cat([
            feat_vox.index_select(0, nearest_idx), local_feat,
        ], dim=-1))
        return {
            "point_tokens": point_tokens,
            "P_ds": sampled_xyz,
            "idx_ds": idx_ds,
            "offset_ds": offset_ds,
        }

    def encode_image_tokens(
        self,
        img: torch.Tensor,
        ray_map_cam: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor | Tuple[int, int]]:
        x_img, image_hw, image_pos_2d = self.image_tokenizer(img)
        if self.use_dino_ray_encoding:
            if ray_map_cam is None:
                raise ValueError("DINO ray encoding is enabled but ray_map_cam is missing.")
            if ray_map_cam.ndim != 4 or ray_map_cam.shape[1] != 3:
                raise ValueError(f"ray_map_cam must be [B,3,H,W], got shape={tuple(ray_map_cam.shape)}")

            ray_map_cam = ray_map_cam.to(device=x_img.device, dtype=x_img.dtype)
            ray_tokens = F.interpolate(
                ray_map_cam,
                size=image_hw,
                mode="bilinear",
                align_corners=False,
            )
            ray_tokens = ray_tokens.flatten(2).transpose(1, 2).contiguous()
            ray_tokens = F.normalize(ray_tokens, dim=-1, eps=1e-6)
            ray_feat = self.image_ray_proj(ray_tokens)
            x_img = self.image_ray_fuse(torch.cat([x_img, ray_feat], dim=-1))

        return {
            "image_tokens": x_img,
            "image_hw": image_hw,
            "image_pos_2d": image_pos_2d,
        }

    @staticmethod
    def _interleave_point_image_tokens(
        point_tokens: torch.Tensor,
        offset_point: torch.Tensor,
        image_tokens: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        device = point_tokens.device
        B, Nimg, C = image_tokens.shape

        counts_point = offset2bincount(offset_point).to(torch.long)
        if counts_point.numel() != B:
            raise ValueError(
                f"Batch size mismatch: point batch={counts_point.numel()}, image batch={B}"
            )

        x_chunks: List[torch.Tensor] = []
        point_take_idx_chunks: List[torch.Tensor] = []

        offset_view_vals: List[int] = []
        offset_sample_vals: List[int] = []

        point_start = 0
        running_total = 0

        for b in range(B):
            n_point = int(counts_point[b].item())
            point_end = point_start + n_point

            x_p = point_tokens[point_start:point_end]

            x_i = image_tokens[b]

            x_chunks.extend([x_p, x_i])

            point_take_idx_chunks.append(
                torch.arange(n_point, device=device, dtype=torch.long) + running_total
            )

            running_total += n_point
            offset_view_vals.append(running_total)
            running_total += Nimg
            offset_view_vals.append(running_total)
            offset_sample_vals.append(running_total)
            point_start = point_end

        x_all = torch.cat(x_chunks, dim=0) if x_chunks else point_tokens.new_zeros((0, C))
        point_take_idx = (
            torch.cat(point_take_idx_chunks, dim=0)
            if point_take_idx_chunks
            else torch.zeros((0,), device=device, dtype=torch.long)
        )

        offset_view_mm = torch.tensor(offset_view_vals, device=device, dtype=torch.long)
        offset_sample_mm = torch.tensor(offset_sample_vals, device=device, dtype=torch.long)
        return x_all, offset_view_mm, offset_sample_mm, point_take_idx

    def forward(
        self,
        pc_xyz: torch.Tensor,
        pc_feat: torch.Tensor,
        offset: torch.Tensor,
        img: torch.Tensor,
        ray_map_cam: Optional[torch.Tensor] = None,
        pc_pos_enc: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if pc_feat.ndim != 2 or pc_feat.shape[1] != self.point_in_channels:
            raise ValueError(
                f"pc_feat must be [N,{self.point_in_channels}], got {tuple(pc_feat.shape)}"
            )
        if self.fps_source == "input":
            point_out = self.encode_input_fps_tokens(pc_xyz, pc_feat, offset)
        else:
            point_backbone_out = self.encode_point_backbone(pc_xyz, pc_feat, offset)
            point_out = self.downsample_point_tokens(
                point_tokens=point_backbone_out["point_tokens"],
                point_xyz=point_backbone_out["point_xyz"],
                point_input_idx=point_backbone_out["point_input_idx"],
                point_offset=point_backbone_out["point_offset"],
            )
        x_point = point_out["point_tokens"]
        P_ds = point_out["P_ds"]
        idx_ds = point_out["idx_ds"]
        offset_ds = point_out["offset_ds"]

        if self.use_point_abs_encoding:
            if pc_pos_enc is None:
                raise ValueError("Point absolute-position encoding requires pc_pos_enc.")
            pc_pos_enc = pc_pos_enc.to(device=P_ds.device, dtype=P_ds.dtype)
            if pc_pos_enc.ndim != 2 or pc_pos_enc.shape[1] != 6:
                raise ValueError(f"pc_pos_enc must be [N,6], got shape={tuple(pc_pos_enc.shape)}")
            P_ds_pos = sampled_position_encoding(
                pc_pos_enc, idx_ds, offset_ds, self.point_position_center,
            )
            point_abs_feat = self.point_abs_proj(P_ds_pos)
            x_point = self.point_abs_fuse(torch.cat([x_point, point_abs_feat], dim=-1))
        image_out = self.encode_image_tokens(img, ray_map_cam=ray_map_cam)
        x_img = image_out["image_tokens"]
        image_hw = image_out["image_hw"]


        x_all, offset_view_mm, offset_sample_mm, point_take_idx = self._interleave_point_image_tokens(
            point_tokens=x_point,
            offset_point=offset_ds,
            image_tokens=x_img,
        )

        if self.use_transformer and self.transformer is not None and x_all.numel() > 0:
            x_all = self.transformer(
                x_all,
                offset_view_mm,
                offset_sample_mm,
                perm_sample=None,
                inv_perm_sample=None,
            )

        x_point_fused = x_all.index_select(0, point_take_idx)

        out = {
            "P_ds": P_ds,
            "idx_ds": idx_ds,
            "offset_ds": offset_ds,
            "image_hw": torch.tensor(image_hw, device=pc_xyz.device, dtype=torch.long),
        }


        pred_res = self.head(x_point_fused)
        pred_all = pred_res

        out.update(
            {
                "pred_all": pred_all,
                "pred_res": pred_res,
            }
        )
        return out
