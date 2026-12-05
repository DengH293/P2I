# layers.py
# -*- coding: utf-8 -*-


from __future__ import annotations

from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.autograd import Function

# pointops KNN CUDA extension (requires pre-installation of pointops)
from pointops._C import knn_query_cuda

# flash-attn varlen interface (requires flash-attn v2+ with CUDA support)
try:
    from flash_attn import flash_attn_varlen_qkvpacked_func
except Exception as e:
    raise ImportError(
        "flash_attn not found. Please install and ensure it is available "
        "(recommended v2+ with CUDA support)."
    ) from e

# spconv sparse convolution library (requires spconv v2+; see README.md)
try:
    import spconv.pytorch as spconv
except Exception as e:
    raise ImportError(
        "spconv not found. Please install the version matching your CUDA toolkit "
        "(see README.md, e.g. pip install spconv-cu120==2.3.6 cumm-cu120==0.4.11)."
    ) from e


# -----------------------------------------------------------------------------
# Offset / batch helpers
# -----------------------------------------------------------------------------

@torch.inference_mode()
def offset2bincount(offset: torch.Tensor) -> torch.Tensor:
    """
    offset: [B] prefix sum, e.g. [N1, N1+N2, ..., sumN]
    return: [B] counts, e.g. [N1, N2, ..., NB]
    """
    return torch.diff(
        offset,
        prepend=torch.tensor([0], device=offset.device, dtype=offset.dtype),
    )


@torch.inference_mode()
def offset2batch(offset: torch.Tensor) -> torch.Tensor:
    """
    offset: [B] -> batch_id: [sumN]
    Example: offset=[2,5] -> batch=[0,0,1,1,1]
    """
    bincount = offset2bincount(offset)
    return torch.arange(len(bincount), device=offset.device, dtype=torch.long).repeat_interleave(bincount)


# -----------------------------------------------------------------------------
# KNN query (CUDA)
# -----------------------------------------------------------------------------

class KNNQuery(Function):
    @staticmethod
    def forward(
        ctx,
        nsample: int,
        xyz: torch.Tensor,
        offset: torch.Tensor,
        new_xyz: torch.Tensor = None,
        new_offset: torch.Tensor = None,
    ):
        """
        Inputs:
          xyz:       [N, 3]
          offset:    [B] prefix sum
          new_xyz:   [M, 3] (if None, equals xyz)
          new_offset:[B] (if None, equals offset)

        Outputs:
          idx:  [M, nsample] int32, -1 is padding
          dist: [M, nsample] float32 Euclidean distance
        """
        if new_xyz is None or new_offset is None:
            new_xyz = xyz
            new_offset = offset
        assert xyz.is_contiguous() and new_xyz.is_contiguous()

        m = new_xyz.shape[0]
        device = xyz.device

        idx = torch.zeros((m, nsample), device=device, dtype=torch.int32)
        dist2 = torch.zeros((m, nsample), device=device, dtype=torch.float32)

        knn_query_cuda(
            m,
            nsample,
            xyz,
            new_xyz,
            offset.int(),
            new_offset.int(),
            idx,
            dist2,
        )
        return idx, torch.sqrt(dist2)


def knn_query(
    nsample: int,
    xyz: torch.Tensor,
    offset: torch.Tensor,
    new_xyz: torch.Tensor = None,
    new_offset: torch.Tensor = None,
):
    """Thin wrapper over the CUDA extension."""
    return KNNQuery.apply(nsample, xyz, offset, new_xyz, new_offset)


# -----------------------------------------------------------------------------
# Small blocks: BN/MLP
# -----------------------------------------------------------------------------

class PointBatchNorm(nn.Module):
    """BatchNorm1d wrapper for point features: supports [N,C] and [N,L,C]."""

    def __init__(self, embed_channels: int):
        super().__init__()
        self.norm = nn.BatchNorm1d(embed_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            # [N,L,C] -> [N,C,L] -> BN -> [N,L,C]
            return self.norm(x.transpose(1, 2).contiguous()).transpose(1, 2).contiguous()
        if x.dim() == 2:
            return self.norm(x)
        raise NotImplementedError("PointBatchNorm only supports 2D or 3D tensors.")


def create_linear_block1d(
    in_channels: int,
    out_channels: int,
    bn: bool = True,
    act: bool = True,
) -> nn.Sequential:
    """Linear -> [BN] -> [ReLU]."""
    layers: List[nn.Module] = [nn.Linear(in_channels, out_channels)]
    if bn:
        layers.append(PointBatchNorm(out_channels))
    if act:
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class LayerScale(nn.Module):
    """LayerScale: y = x * gamma."""

    def __init__(self, dim: int, init_values: Union[float, Tensor] = 1e-5, inplace: bool = False):
        super().__init__()
        self.inplace = inplace
        self.gamma = nn.Parameter(float(init_values) * torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        return x.mul_(self.gamma) if self.inplace else x * self.gamma


class Mlp(nn.Module):
    """Standard Transformer MLP."""

    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        act_layer: type[nn.Module] = nn.GELU,
        drop: float = 0.0,
        bias: bool = True,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features

        self.fc1 = nn.Linear(in_features, hidden_features, bias=bias)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features, bias=bias)
        self.drop = nn.Dropout(drop)

    def forward(self, x: Tensor) -> Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


# -----------------------------------------------------------------------------
# FlashAttention (varlen)
# -----------------------------------------------------------------------------


def _offset_to_cu_seqlens(offset: torch.Tensor) -> Tuple[torch.Tensor, int]:
    """
    offset: [B] prefix sum
    Returns:
      cu_seqlens: [B+1] int32 prefix sum starting with 0
      max_seqlen: int
    """
    assert offset.dim() == 1, "offset must be [B]"
    device = offset.device
    seqlens = torch.diff(
        torch.cat([torch.zeros(1, dtype=offset.dtype, device=device), offset])
    ).to(torch.int32)  # [B]
    cu = torch.zeros(seqlens.numel() + 1, dtype=torch.int32, device=device)
    cu[1:] = torch.cumsum(seqlens, dim=0)
    return cu, int(seqlens.max().item()) if seqlens.numel() > 0 else 0


class FlashMHAVarLen(nn.Module):
    """
    Varlen self-attention (Q=K=V) using flash-attn varlen API.
    Input:  x [sumN, C], offset [B]
    Output: x' [sumN, C]

    Optional QK LayerNorm is applied per-head (on head_dim).
    """

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dropout: float = 0.0,
        softmax_scale: Optional[float] = None,
        qk_norm: bool = True,
    ):
        super().__init__()
        assert d_model % nhead == 0, "d_model must be divisible by nhead"
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.dropout = float(dropout)
        self.softmax_scale = softmax_scale
        self.qk_norm = bool(qk_norm)

        self.W_qkv = nn.Linear(d_model, 3 * d_model, bias=True)
        self.W_out = nn.Linear(d_model, d_model, bias=True)

        if self.qk_norm:
            self.q_norm = nn.LayerNorm(self.head_dim, eps=1e-6)
            self.k_norm = nn.LayerNorm(self.head_dim, eps=1e-6)
        else:
            self.q_norm = None
            self.k_norm = None


    def forward(
        self,
        x: torch.Tensor,
        offset: torch.Tensor,
    ) -> torch.Tensor:
        assert x.is_cuda and offset.is_cuda, "FlashMHAVarLen requires CUDA tensors"
        sumN, C = x.shape
        H = self.nhead
        Dh = self.head_dim
        assert C == self.d_model

        qkv = self.W_qkv(x).view(sumN, 3, H, Dh).contiguous()  # [sumN, 3, H, Dh]

        if self.qk_norm:
            q = self.q_norm(qkv[:, 0]).to(qkv.dtype)
            k = self.k_norm(qkv[:, 1]).to(qkv.dtype)
            qkv[:, 0] = q
            qkv[:, 1] = k


        cu, max_s = _offset_to_cu_seqlens(offset)

        # flash-attn expects fp16/bf16
        p = self.dropout if self.training else 0.0

        out = flash_attn_varlen_qkvpacked_func(
            qkv.to(torch.bfloat16),
            cu,
            max_seqlen=max_s,
            dropout_p=p,
            softmax_scale=self.softmax_scale,
            causal=False,
        )  # [sumN, H, Dh]

        out = out.to(qkv.dtype).reshape(sumN, C).contiguous().to(x.dtype)
        out = self.W_out(out)
        return out


# -----------------------------------------------------------------------------
# SparseConv geometric encoder (downsample)
# -----------------------------------------------------------------------------

def _build_sparse_coords_from_points(P: torch.Tensor, offset: torch.Tensor, voxel_size: float) -> torch.Tensor:
    """
    Build spconv coordinates from points with per-batch normalization.
    P:      [N,3]
    offset: [B] prefix sum
    Return:
      coords4: [N,4] int32 (b,z,y,x)
    """
    device = P.device
    B = int(offset.numel())
    batch = offset2batch(offset).to(torch.int32)  # [N]

    # Per-batch min shift to avoid negative coordinates
    P_min = torch.full((B, 3), 1e9, device=device, dtype=P.dtype)
    b_long = batch.to(torch.long)
    P_min.scatter_reduce_(0, b_long[:, None].expand(-1, 3), P, reduce="amin", include_self=True)
    P_shift = P - P_min.index_select(0, b_long)

    q = torch.floor(P_shift / float(voxel_size)).to(torch.int32)  # [N,3] xyz voxel
    coords4 = torch.stack([batch, q[:, 2], q[:, 1], q[:, 0]], dim=1).contiguous()  # (b,z,y,x)
    return coords4


def _ravel_key(coords4: torch.Tensor, max_zyx: torch.Tensor) -> torch.Tensor:
    """
    coords4:  [M,4] int32 (b,z,y,x)
    max_zyx:  [3] int64 (Z,Y,X) inclusive maxima
    Return:
      raveled key for stable sorting
    """
    c = coords4.to(torch.int64)
    b, z, y, x = c[:, 0], c[:, 1], c[:, 2], c[:, 3]
    Z, Y, X = max_zyx[0], max_zyx[1], max_zyx[2]
    return (((b * (Z + 1) + z) * (Y + 1) + y) * (X + 1) + x)


class SparseBNReLU(spconv.SparseModule):
    def __init__(self, C: int):
        super().__init__()
        self.bn = nn.BatchNorm1d(C)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: spconv.SparseConvTensor) -> spconv.SparseConvTensor:
        feat = self.act(self.bn(x.features))
        return x.replace_feature(feat)


class SparseResBlock(spconv.SparseModule):
    """
    Residual block for spconv SparseConvTensor (SubMConv only).
    """

    def __init__(self, C: int, indice_key: str):
        super().__init__()
        self.conv1 = spconv.SubMConv3d(C, C, kernel_size=3, padding=1, bias=False, indice_key=indice_key)
        self.bn1 = nn.BatchNorm1d(C)
        self.conv2 = spconv.SubMConv3d(C, C, kernel_size=3, padding=1, bias=False, indice_key=indice_key)
        self.bn2 = nn.BatchNorm1d(C)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: spconv.SparseConvTensor) -> spconv.SparseConvTensor:
        identity_feat = x.features

        out = self.conv1(x)
        out = out.replace_feature(self.act(self.bn1(out.features)))

        out = self.conv2(out)
        out_feat = self.bn2(out.features)

        out_feat = out_feat + identity_feat
        out = out.replace_feature(self.act(out_feat))
        return out


class SparseDownsampleEncoder(nn.Module):
    """
    SparseConv encoder with representative input points at output voxel centers.
    Also provides idx_ds to gather labels/GT from input points.

    Downsample conv: SparseConv3d(k=3, stride=s, padding=1)
    Representative point for each output voxel: the input point nearest to the output voxel center
    (center computed using voxel_size_out = voxel_size_in * output_stride).
    """

    def __init__(
        self,
        in_channels: int = 3,
        channels: Tuple[int, ...] = (64, 128, 256),
        strides: Tuple[int, ...] = (2, 2),
        voxel_size_in: float = 0.05,
        subm_per_stage: int = 1,
    ):
        super().__init__()
        self.voxel_size_in = float(voxel_size_in)
        self.channels = [int(c) for c in channels]
        self.strides = [int(s) for s in strides]
        self.subm_per_stage = int(subm_per_stage)

        # force 3x3 downsample
        self.down_kernel = 3
        self.down_padding = 1

        assert len(self.channels) >= 1, "channels must contain at least one value"
        assert len(self.strides) == len(self.channels) - 1, "len(strides) must equal len(channels)-1"

        self.stride_total = 1
        for s in self.strides:
            self.stride_total *= int(s)
        self.output_stride = self.stride_total

        C0 = self.channels[0]
        self.stem = nn.Sequential(
            nn.Linear(in_channels, C0),
            nn.ReLU(inplace=True),
            nn.Linear(C0, C0),
            nn.ReLU(inplace=True),
        )

        layers: List[nn.Module] = []

        # stage0 (no downsample): residual refine
        for j in range(self.subm_per_stage):
            layers.append(SparseResBlock(C0, indice_key=f"stage0_res{j}"))

        # downsample stages: 3x3x3, stride=s, padding=1 (overlapping receptive field)
        for i, s in enumerate(self.strides):
            Cin = self.channels[i]
            Cout = self.channels[i + 1]
            layers.append(
                spconv.SparseConv3d(
                    Cin,
                    Cout,
                    kernel_size=self.down_kernel,
                    stride=int(s),
                    padding=self.down_padding,
                    bias=False,
                    indice_key=f"down{i}",
                )
            )
            layers.append(SparseBNReLU(Cout))
            for j in range(self.subm_per_stage):
                layers.append(SparseResBlock(Cout, indice_key=f"stage{i+1}_res{j}"))

        self.net = spconv.SparseSequential(*layers)

    @torch.inference_mode()
    def _build_offsets_from_coords(self, coords4: torch.Tensor, B: int) -> torch.Tensor:
        batch = coords4[:, 0].to(torch.long)
        cnt = torch.bincount(batch, minlength=int(B))
        return torch.cumsum(cnt, dim=0).long()

    @torch.inference_mode()
    def _per_batch_min(self, P: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
        """
        Per-batch (here batch==view) minimum used by voxelization shift.
        Returns: [B,3]
        """
        B = int(offset.numel())
        batch = offset2batch(offset).to(torch.long)  # [N]
        P_min = torch.full((B, 3), 1e9, device=P.device, dtype=P.dtype)
        P_min.scatter_reduce_(0, batch[:, None].expand(-1, 3), P, reduce="amin", include_self=True)
        return P_min

    def forward(self, P: torch.Tensor, Feat: torch.Tensor, offset: torch.Tensor):
        """
        Inputs:
          P:      [N,3]
          offset: [B] prefix sum (B == #views)

        Outputs:
          feat_ds: [M, C_last]
          P_ds:    [M, 3]  (picked from original points by nearest-to-voxel-center)
          idx_ds:  [M]     (indices into original P)
          off_ds:  [B]
        """
        device = P.device
        B = int(offset.numel())
        coords_in = _build_sparse_coords_from_points(P, offset, voxel_size=self.voxel_size_in)  # [N,4]
        
        feat_in = self.stem(Feat).contiguous()  # [N,C0]

        spatial_shape = (coords_in[:, 1:].max(0)[0] + 1).tolist()  # [Z,Y,X]
        x = spconv.SparseConvTensor(
            features=feat_in,
            indices=coords_in.contiguous(),
            spatial_shape=spatial_shape,
            batch_size=B,
        )

        # In eval, force fp32 for spconv if needed
        if not self.training:
            x = x.replace_feature(x.features.float())
            with torch.amp.autocast(device_type=x.features.device.type, enabled=False):
                y = self.net(x)
        else:
            y = self.net(x)

        coords_out = y.indices            # [M,4] (b,z,y,x)
        feat_ds = y.features.contiguous() # [M,C_last]

        M = int(coords_out.size(0))
        if M == 0:
            idx_ds = torch.empty((0,), device=device, dtype=torch.long)
            P_ds = P[:0]
            off_ds = offset.new_zeros((B,))
            return feat_ds, P_ds, idx_ds, off_ds

        # Sort by (b,z,y,x) so off_ds is valid
        max_zyx_out = coords_out[:, 1:].to(torch.int64).max(0)[0]
        key_sort = _ravel_key(coords_out, max_zyx_out)
        perm_out = torch.argsort(key_sort, stable=True)

        coords_out = coords_out[perm_out]
        feat_ds = feat_ds[perm_out]

        # Build output offsets (per view)
        off_ds = self._build_offsets_from_coords(coords_out, B=B)
        # Output voxel centers in world coords:
        # voxel_size_out = voxel_size_in * output_stride
        # center = P_min[b] + (xyz_out + 0.5) * voxel_size_out
        P_min = self._per_batch_min(P, offset)  # [B,3]
        voxel_size_out = self.voxel_size_in * float(self.output_stride)

        b = coords_out[:, 0].to(torch.long)                 # [M]
        zyx = coords_out[:, 1:].to(dtype=P.dtype)           # [M,3] (z,y,x)
        xyz = zyx[:, [2, 1, 0]]                             # [M,3] (x,y,z)

        centers = P_min.index_select(0, b) + (xyz + 0.5) * float(voxel_size_out)  # [M,3]
        centers = centers.contiguous()

        # Nearest input point to each output voxel center (within each view group)
        idx_knn, _ = knn_query(
            1,
            P.contiguous(), offset.contiguous(),
            centers, off_ds.contiguous(),
        )  # [M,1] int32
        idx_ds = idx_knn[:, 0].to(torch.long).clamp(min=0)

        P_ds = P.index_select(0, idx_ds).contiguous()
        return feat_ds, P_ds, idx_ds, off_ds


# -----------------------------------------------------------------------------
# Single-stream Transformer (Local by view, Global by sample)
# -----------------------------------------------------------------------------

class TransformerBlock(nn.Module):
    """
    Single-stream block:
      - Local self-attn over offset_view (V segments)
      - Global self-attn over offset_sample (B segments)

    IMPORTANT:
      Global varlen attention requires tokens of each sample to be contiguous.
      We therefore accept (perm_sample, inv_perm_sample) to reorder for global.
    """

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 256,
        dropout: float = 0.0,
        layer_scale_init: float = 0.01,
    ):
        super().__init__()

        self.local_attn = FlashMHAVarLen(
            d_model,
            nhead,
            dropout,
        )
        self.local_norm1 = nn.LayerNorm(d_model, eps=1e-6)
        self.local_ls1 = LayerScale(d_model, init_values=layer_scale_init)
        self.local_ffn = Mlp(d_model, dim_feedforward, d_model, act_layer=nn.GELU, drop=dropout, bias=True)
        self.local_norm2 = nn.LayerNorm(d_model, eps=1e-6)
        self.local_ls2 = LayerScale(d_model, init_values=layer_scale_init)
        self.local_drop = nn.Dropout(dropout)

        self.global_attn = FlashMHAVarLen(
            d_model,
            nhead,
            dropout,
        )
        self.global_norm1 = nn.LayerNorm(d_model, eps=1e-6)
        self.global_ls1 = LayerScale(d_model, init_values=layer_scale_init)
        self.global_ffn = Mlp(d_model, dim_feedforward, d_model, act_layer=nn.GELU, drop=dropout, bias=True)
        self.global_norm2 = nn.LayerNorm(d_model, eps=1e-6)
        self.global_ls2 = LayerScale(d_model, init_values=layer_scale_init)
        self.global_drop = nn.Dropout(dropout)


    def _attn_ffn(
        self,
        x: torch.Tensor,
        offset: torch.Tensor,
        attn: nn.Module,
        norm1: nn.Module,
        ls1: nn.Module,
        drop: nn.Module,
        ffn: nn.Module,
        norm2: nn.Module,
        ls2: nn.Module,
    ) -> torch.Tensor:
        # Pre-LN + Attn
        y = norm1(x)
        attn_out = attn(y, offset)
        x = x + drop(ls1(attn_out))
        # Pre-LN + FFN
        y2 = norm2(x)
        ffn_out = ffn(y2)
        x = x + drop(ls2(ffn_out))
        return x

    def forward(
        self,
        x: torch.Tensor,
        offset_view: torch.Tensor,
        offset_sample: torch.Tensor,
        perm_sample: Optional[torch.Tensor] = None,
        inv_perm_sample: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Local: no reorder (already contiguous per view in offset_view)
        x = self._attn_ffn(
            x, offset_view,
            self.local_attn,
            self.local_norm1, self.local_ls1, self.local_drop,
            self.local_ffn, self.local_norm2, self.local_ls2
        )

        # Global: reorder -> varlen attention -> invert back
        if perm_sample is not None:
            assert inv_perm_sample is not None, "inv_perm_sample must be provided with perm_sample"
            if x.numel() == 0:
                return x
            x_perm = x.index_select(0, perm_sample)
            x_perm = self._attn_ffn(
                x_perm, offset_sample,
                self.global_attn,
                self.global_norm1, self.global_ls1, self.global_drop,
                self.global_ffn, self.global_norm2, self.global_ls2
            )
            x = x_perm.index_select(0, inv_perm_sample)
        else:
            x = self._attn_ffn(
                x, offset_sample,
                self.global_attn,
                self.global_norm1, self.global_ls1, self.global_drop,
                self.global_ffn, self.global_norm2, self.global_ls2
            )

        return x


class AlternatingTransformer(nn.Module):
    """Stacked single-stream Transformer blocks."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        num_layers: int,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.layers = nn.ModuleList([
            TransformerBlock(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
            )
            for _ in range(num_layers)
        ])

    def forward(
        self,
        x: torch.Tensor,
        offset_view: torch.Tensor,
        offset_sample: torch.Tensor,
        perm_sample: Optional[torch.Tensor] = None,
        inv_perm_sample: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        for blk in self.layers:
            x = blk(
                x,
                offset_view,
                offset_sample,
                perm_sample=perm_sample,
                inv_perm_sample=inv_perm_sample,
            )
        return x


# -----------------------------------------------------------------------------
# Head
# -----------------------------------------------------------------------------

class CoordinateHead(nn.Module):
    """Per-point 3D prediction head. Output: [N,3]."""

    def __init__(self, in_channels: int, hidden_dim: int = 128):
        super().__init__()
        self.dec = nn.Sequential(
            nn.Linear(in_channels, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 3, bias=False),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        # Keep head math in fp32 for stability
        with torch.amp.autocast(feat.device.type, enabled=False):
            pred = self.dec(feat.float())
        return pred

from pointops._C import farthest_point_sampling_cuda


class FarthestPointSampling(Function):
    @staticmethod
    def forward(ctx, xyz, offset, new_offset):
        """
        input: coords: (n, 3), offset: (b), new_offset: (b)
        output: idx: (m)
        """
        assert xyz.is_contiguous()
        n, b, n_max = xyz.shape[0], offset.shape[0], offset[0]
        for i in range(1, b):
            n_max = max(offset[i] - offset[i - 1], n_max)
        idx = torch.zeros(new_offset[b - 1].item(), dtype=torch.int, device=xyz.device)
        tmp = torch.ones(n, dtype=torch.float, device=xyz.device) * 1e10
        farthest_point_sampling_cuda(
            b, n_max, xyz, offset.int(), new_offset.int(), tmp, idx
        )
        del tmp
        return idx


farthest_point_sampling = FarthestPointSampling.apply
