# main.py
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial.transform import Rotation
from torch.cuda.amp import GradScaler
from torch.amp import autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

# -----------------------------
# Model / dataset packages
# -----------------------------
from config import load_config, resolve_config_path
from utils.ray_supervision import build_post_fps_ray_targets

BASE_CONFIG = load_config('nuscenes')
from utils import (
    init_distributed_mode,
    cleanup_distributed,
    seed_everything,
    move_to_device,
    AverageMeter,
    count_parameters,
    create_optimizer,
    create_scheduler,
    save_last_checkpoint,
    save_best_checkpoint,
    unwrap_model,
    load_checkpoint,
    is_main_process,
    barrier,
    append_epoch_csv,
    log_message,
    resolve_experiment_paths,
    sync_int_max,
    sync_bool_or,
    sync_scalar_sum_count,
    reduce_tensor_mean,
)

# Dataset implementations are split under datasets/.
from datasets import (
    KittiPCImageDataset,
    NuScenesPCImageDataset,
)


# =========================================================
# Utils
# =========================================================

def str2bool(v):
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in {"true", "1", "yes", "y", "on"}:
        return True
    if s in {"false", "0", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {v}")


def mean_std_from_sums(sum_val: float, sumsq_val: float, count: int):
    if count <= 0:
        return float("nan"), float("nan")
    mean = sum_val / count
    var = max(sumsq_val / count - mean * mean, 0.0)
    std = math.sqrt(var)
    return mean, std


def make_empty_train_stats() -> Dict[str, float]:
    return {
        "loss": float("nan"),
        "rmse": float("nan"),
        "loss_ray_aux": float("nan"),
        "ray_aux_angle_deg": float("nan"),
        "ray_aux_match_count": 0,
        "rte": float("nan"),
        "rte_std": float("nan"),
        "rre": float("nan"),
        "rre_std": float("nan"),
        "acc": float("nan"),
        "num_pose_samples": 0,
        "lr": float("nan"),
        "skipped_iters": 0,
    }


def build_pose_csv_entries(prefix: str, stats: Dict[str, float]) -> Dict[str, float]:
    return {
        f"{prefix}loss": stats["loss"],
        f"{prefix}rmse": stats["rmse"],
        f"{prefix}loss_ray_aux": stats.get("loss_ray_aux", float("nan")),
        f"{prefix}ray_aux_angle_deg": stats.get("ray_aux_angle_deg", float("nan")),
        f"{prefix}ray_aux_match_count": stats.get("ray_aux_match_count", 0),
        f"{prefix}rte_mean": stats["rte"],
        f"{prefix}rte_std": stats["rte_std"],
        f"{prefix}rre_mean": stats["rre"],
        f"{prefix}rre_std": stats["rre_std"],
        f"{prefix}acc": stats["acc"],
        f"{prefix}pose_n": stats["num_pose_samples"],
        f"{prefix}skipped_iters": stats["skipped_iters"],
    }


def format_acc_threshold_message(args) -> str:
    return f"ACC threshold: RTE < {args.acc_rte_thresh}, RRE < {args.acc_rre_thresh} deg"


def is_out_of_memory_error(exc: BaseException) -> bool:
    oom_error_type = getattr(torch, "OutOfMemoryError", RuntimeError)
    if isinstance(exc, oom_error_type):
        return True
    if not isinstance(exc, RuntimeError):
        return False
    return "out of memory" in str(exc).lower()


def sync_true_ranks(flag: bool, device: torch.device) -> list[int]:
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        return [0] if flag else []

    local_flag = torch.tensor([1 if flag else 0], device=device, dtype=torch.int32)
    gathered = [torch.zeros_like(local_flag) for _ in range(torch.distributed.get_world_size())]
    torch.distributed.all_gather(gathered, local_flag)
    return [rank for rank, value in enumerate(gathered) if int(value.item()) != 0]


def clear_cuda_cache_if_available(device: torch.device):
    if device.type != "cuda" or not torch.cuda.is_available():
        return
    torch.cuda.empty_cache()
    torch.cuda.empty_cache()


def log_oom_skip(
    *,
    stage: str,
    epoch: int,
    iteration: int,
    device: torch.device,
    log_txt_path,
    oom_ranks: list[int],
    local_error: BaseException | None = None,
):
    clear_cuda_cache_if_available(device)

    msg = (
        f"[Warn] OOM detected during {stage} at epoch={epoch:03d}, iter={iteration:04d}. "
        f"Cleared CUDA cache when available and skipped this batch."
    )
    if oom_ranks:
        msg += f" ranks={oom_ranks}"
    if local_error is not None:
        msg += f" local_error={str(local_error).strip().splitlines()[0]}"
    log_message(msg, log_txt_path)


# =========================================================
# Source snapshot
# =========================================================

def save_python_source_snapshot(exp_dir: Path, project_root: Path | None = None):
    """Save a snapshot of all .py files under project_root to exp_dir/source_code."""
    if not is_main_process():
        return

    if project_root is None:
        project_root = Path(__file__).resolve().parent

    source_dir = exp_dir / "source_code"
    source_dir.mkdir(parents=True, exist_ok=True)

    exp_dir = exp_dir.resolve()
    project_root = project_root.resolve()

    for root, dirs, files in os.walk(project_root):
        root_path = Path(root).resolve()

        # Exclude the experiment output directory to avoid recursive copying.
        if root_path == exp_dir or exp_dir in root_path.parents:
            continue

        dirs[:] = [d for d in dirs if d not in {"__pycache__", ".ipynb_checkpoints", ".git", ".idea", ".vscode", ".venv", "runs", "data", "checkpoints", "outputs"}]

        for fname in files:
            if not fname.endswith(".py"):
                continue

            src_path = root_path / fname
            rel_path = src_path.relative_to(project_root)
            dst_path = source_dir / rel_path
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_path, dst_path)


# =========================================================
# Collate function
# =========================================================

def collate_image_pc(batch):
    """
    Each sample must provide:
        - pc_points_input_norm: [Ni, 3]      # network input points after center+scale normalization
        - pc_points_gt_cam: [Ni, 3]          # GT camera-frame points (scaled)
        - pc_points_input_phys: [Ni, 3]      # augmented input points in physical coordinates for SVD
        - pc_feats: [Ni, C]
        - img_input: [C, H, W]

    Returns:
        - pc_xyz: [N_total, 3]
        - pc_points_gt_cam: [N_total, 3]
        - pc_points_input_phys: [N_total, 3]
        - pc_feats: [N_total, C]
        - offset: [B]
        - img_input: [B, C, H, W]
    """
    if len(batch) == 0:
        raise ValueError("Empty batch received in collate_image_pc.")

    out: Dict[str, Any] = {}

    # -------- image --------
    img_key = "img_input"
    imgs = []
    for sample in batch:
        img = sample[img_key]
        if not torch.is_tensor(img):
            raise TypeError(f"{img_key} must be a torch.Tensor, got {type(img)}")
        if img.dim() != 3:
            raise ValueError(f"{img_key} must be [C,H,W], got shape={tuple(img.shape)}")
        imgs.append(img)
    out[img_key] = torch.stack(imgs, dim=0)   # [B,C,H,W]

    # -------- point cloud --------
    pc_list = []
    gt_list = []
    feat_list = []
    input_phys_list = []
    pos_enc_list = []
    gt_raw_list = []
    offset = []
    total = 0

    for sample in batch:
        pc = sample["pc_points_input_norm"]
        gt = sample["pc_points_gt_cam"]
        feats = sample["pc_feats"]
        input_phys = sample["pc_points_input_phys"]
        pos_enc = sample.get("pc_points_input_pos")

        if not torch.is_tensor(pc) or not torch.is_tensor(gt) or not torch.is_tensor(feats) or not torch.is_tensor(input_phys):
            raise TypeError("pc_points_input_norm / pc_points_gt_cam / pc_feats / pc_points_input_phys must be tensors.")
        if pos_enc is not None and not torch.is_tensor(pos_enc):
            raise TypeError(f"pc_points_input_pos must be a torch.Tensor, got {type(pos_enc)}")

        if pc.dim() != 2 or pc.shape[-1] != 3:
            raise ValueError(f"pc_points_input_norm must be [N,3], got {tuple(pc.shape)}")
        if gt.dim() != 2 or gt.shape[-1] != 3:
            raise ValueError(f"pc_points_gt_cam must be [N,3], got {tuple(gt.shape)}")
        if input_phys.dim() != 2 or input_phys.shape[-1] != 3:
            raise ValueError(f"pc_points_input_phys must be [N,3], got {tuple(input_phys.shape)}")
        if pos_enc is not None and (pos_enc.dim() != 2 or pos_enc.shape[-1] != 6):
            raise ValueError(f"pc_points_input_pos must be [N,6], got {tuple(pos_enc.shape)}")
        if feats.dim() != 2:
            raise ValueError(f"pc_feats must be [N,C], got {tuple(feats.shape)}")

        if pc.shape[0] != gt.shape[0]:
            raise ValueError(
                f"pc_points_input_norm and pc_points_gt_cam must have same point count, "
                f"got {pc.shape[0]} vs {gt.shape[0]}"
            )
        if pc.shape[0] != input_phys.shape[0]:
            raise ValueError(
                f"pc_points_input_norm and pc_points_input_phys must have same point count, "
                f"got {pc.shape[0]} vs {input_phys.shape[0]}"
            )
        if pc.shape[0] != feats.shape[0]:
            raise ValueError(
                f"pc_points_input_norm and pc_feats must have same point count, "
                f"got {pc.shape[0]} vs {feats.shape[0]}"
            )
        if pos_enc is not None and pc.shape[0] != pos_enc.shape[0]:
            raise ValueError(
                f"pc_points_input_norm and pc_points_input_pos must have same point count, "
                f"got {pc.shape[0]} vs {pos_enc.shape[0]}"
            )

        pc_list.append(pc)
        gt_list.append(gt)
        feat_list.append(feats)
        input_phys_list.append(input_phys)
        if pos_enc is not None:
            pos_enc_list.append(pos_enc)

        if "pc_points_gt_cam_raw" in sample and torch.is_tensor(sample["pc_points_gt_cam_raw"]):
            gt_raw_list.append(sample["pc_points_gt_cam_raw"])

        total += pc.shape[0]
        offset.append(total)

    if 0 < len(pos_enc_list) < len(batch):
        raise ValueError("Inconsistent batch: some samples are missing 'pc_points_input_pos'.")

    out["pc_xyz"] = torch.cat(pc_list, dim=0)                       # [N_total, 3]
    out["pc_points_gt_cam"] = torch.cat(gt_list, dim=0)            # [N_total, 3]
    out["pc_points_input_phys"] = torch.cat(input_phys_list, dim=0) # [N_total, 3]
    out["pc_feats"] = torch.cat(feat_list, dim=0)                  # [N_total, C]
    out["offset"] = torch.tensor(offset, dtype=torch.long)         # [B]
    if len(pos_enc_list) == len(batch):
        out["pc_pos_enc"] = torch.cat(pos_enc_list, dim=0)

    if len(gt_raw_list) == len(batch):
        out["pc_points_gt_cam_raw"] = torch.cat(gt_raw_list, dim=0)

    # -------- optional fields --------
    optional_stack_keys = [
        "K", "K_4", "K_full",
        "index",
        "pc_center",
        "pc_scale",
        "ray_map_cam",
        "pc_input_norm_to_phys_rot",
        "R_aug",
        "T_cam_from_pc",
        "T_cam_from_input",
    ]
    optional_keep_list_keys = [
        "ray_uv_full",
        "pc_points_vis_cam",
    ]

    for key in optional_stack_keys:
        if key in batch[0]:
            vals = [sample[key] for sample in batch]
            if torch.is_tensor(vals[0]):
                out[key] = torch.stack(vals, dim=0)
            else:
                out[key] = vals

    for key in optional_keep_list_keys:
        if key in batch[0]:
            out[key] = [sample[key] for sample in batch]

    return out


# =========================================================
# Dataset / Dataloader
# =========================================================

def resolve_data_path(args) -> str:
    if args.dataset_type not in {"kitti", "nuscenes"}:
        raise ValueError(f"Unsupported dataset_type: {args.dataset_type}")
    root = Path(args.data_path).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")
    return str(root)


def build_dataset(args, mode: str):
    dataset_type = str(getattr(args, "dataset_type", "kitti")).strip().lower()
    args.resolved_data_path = resolve_data_path(args)
    if dataset_type == "kitti":
        return KittiPCImageDataset(args, mode=mode)
    if dataset_type == "nuscenes":
        return NuScenesPCImageDataset(args, mode=mode)
    raise ValueError(f"Unsupported dataset_type: {dataset_type}")


def build_dataloader(args, dataset, training: bool):
    if args.distributed:
        sampler = DistributedSampler(
            dataset,
            shuffle=training,
            drop_last=training,
        )
    else:
        sampler = None

    val_bs = max(1, args.batch_size // 4)

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size if training else val_bs,
        shuffle=(sampler is None and training),
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=training,
        collate_fn=collate_image_pc,
        worker_init_fn=None,
        persistent_workers=(args.num_workers > 0),
    )
    return loader, sampler


# =========================================================
# Model / Loss
# =========================================================

def build_model(args) -> nn.Module:
    # Data tools, configuration and CPU geometry tests do not need CUDA extensions.
    from models.p2i import P2I

    img_input_mode = str(getattr(args, "img_input_mode", "rgb_ray")).strip().lower()
    if img_input_mode == "rgb":
        img_in_channels = 3
    elif img_input_mode == "rgb_ray":
        img_in_channels = 6
    else:
        raise ValueError(f"Unsupported img_input_mode: {img_input_mode}")

    model = P2I(
        base_channels=args.base_channels,
        point_in_channels=getattr(args, 'point_in_channels', 7),
        nhead=args.nhead,
        dim_feedforward=args.dim_feedforward,
        transformer_layers=args.transformer_layers,
        dropout=args.dropout,
        dec_hidden_dim=args.dec_hidden_dim,
        point_voxel_size=args.point_voxel_size,
        fps_n=args.fps_n,
        fps_source=getattr(args, "fps_source", "sparse"),
        sparse_downsample_stages=getattr(args, "sparse_downsample_stages", 4),
        img_in_channels=img_in_channels,
        image_pretrained=args.image_pretrained,
        dino_model_name=args.dino_model_name,
        dino_checkpoint=(args.dino_checkpoint or None),
        dino_freeze_backbone=args.dino_freeze_backbone,
        dino_trainable_blocks=getattr(args, 'dino_trainable_blocks', -1),
        use_dino_ray_encoding=args.use_dino_ray_encoding,
        dino_ray_encoding_dim=args.dino_ray_encoding_dim,
        use_point_abs_encoding=args.use_point_abs_encoding,
        point_abs_encoding_dim=args.point_abs_encoding_dim,
        point_position_center=getattr(args, "point_position_center", "input"),
    )
    return model


def forward_model(model: nn.Module, batch: Dict[str, Any], args) -> Dict[str, torch.Tensor]:
    img_key = "img_input" if "img_input" in batch else "img"
    if img_key not in batch:
        raise KeyError("Batch must contain either 'img_input' or 'img'.")


    out = model(
        pc_xyz=batch["pc_xyz"],
        pc_feat=batch["pc_feats"],
        offset=batch["offset"],
        img=batch[img_key],
        ray_map_cam=batch.get("ray_map_cam"),
        pc_pos_enc=batch.get("pc_pos_enc"),
    )

    return out


def compute_ray_angle_aux_loss(
    args,
    batch: Dict[str, Any],
    out: Dict[str, torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    pred_all = out["pred_all"]
    zero = pred_all.new_zeros(())

    ray_loss_weight = float(getattr(args, "ray_angle_loss_weight", 0.0) or 0.0)
    if ray_loss_weight <= 0.0:
        return zero, zero, 0

    idx_ds = out["idx_ds"].long()
    if idx_ds.numel() == 0:
        return zero, zero, 0

    point_ray_dirs, point_ray_valid = build_post_fps_ray_targets(batch, out)
    if point_ray_valid.dtype != torch.bool:
        point_ray_valid = point_ray_valid > 0

    ray_match_count = int(point_ray_valid.long().sum().item())
    if ray_match_count <= 0:
        return zero, zero, 0

    pred_points = pred_all[point_ray_valid]
    target_rays = point_ray_dirs[point_ray_valid]
    pred_rays = F.normalize(pred_points, dim=-1, eps=1e-6)
    target_rays = F.normalize(target_rays, dim=-1, eps=1e-6)
    cos_sim = torch.sum(pred_rays * target_rays, dim=-1).clamp(-1.0, 1.0)
    loss_ray_aux = (1.0 - cos_sim).mean()
    ray_aux_angle_deg = torch.rad2deg(torch.acos(cos_sim)).mean()
    return loss_ray_aux, ray_aux_angle_deg, ray_match_count


def compute_loss(
    args,
    batch: Dict[str, Any],
    out: Dict[str, torch.Tensor],
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Coordinate MSE plus the configured auxiliary ray loss:
        align pred_all to pc_points_gt_cam[idx_ds]
    """
    pred_all = out["pred_all"]      # [M,3]
    idx_ds = out["idx_ds"].long()   # [M]
    gt_all = batch["pc_points_gt_cam"]  # [N_total,3]

    gt_ds = gt_all.index_select(0, idx_ds)  # [M,3]
    zero = pred_all.new_zeros(())


    loss_mse = F.mse_loss(pred_all, gt_ds)
    rmse = torch.sqrt(loss_mse + 1e-12)
    loss_ray_aux, ray_aux_angle_deg, ray_aux_match_count = compute_ray_angle_aux_loss(args, batch, out)
    loss_total = loss_mse + float(getattr(args, "ray_angle_loss_weight", 0.0) or 0.0) * loss_ray_aux

    loss_dict = {
        "loss": loss_total,
        "loss_total": loss_total.detach(),
        "loss_mse": loss_mse.detach(),
        "rmse": rmse.detach(),
        "loss_ray_aux": loss_ray_aux.detach(),
        "ray_aux_angle_deg": ray_aux_angle_deg.detach(),
        "ray_aux_match_count": torch.tensor(ray_aux_match_count, device=pred_all.device, dtype=torch.long),
    }
    return loss_total, loss_dict


# =========================================================
# Pose recovery / metrics
# =========================================================

def kabsch_rigid_transform(src: torch.Tensor, tgt: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    src: [N,3]
    tgt: [N,3]
    return:
        R: [3,3]
        t: [3]
    """
    if src.ndim != 2 or tgt.ndim != 2 or src.shape != tgt.shape or src.shape[1] != 3:
        raise ValueError(f"Invalid shapes for kabsch: src={tuple(src.shape)}, tgt={tuple(tgt.shape)}")
    if src.shape[0] < 3:
        raise ValueError("At least 3 points are required for rigid transform recovery.")

    src_centroid = src.mean(dim=0)
    tgt_centroid = tgt.mean(dim=0)

    src_centered = src - src_centroid
    tgt_centered = tgt - tgt_centroid

    H = src_centered.transpose(0, 1) @ tgt_centered
    U, _, Vh = torch.linalg.svd(H)

    R = Vh.transpose(0, 1) @ U.transpose(0, 1)

    if torch.det(R) < 0:
        Vh = Vh.clone()
        Vh[-1, :] *= -1.0
        R = Vh.transpose(0, 1) @ U.transpose(0, 1)

    t = tgt_centroid - R @ src_centroid
    return R, t


def get_pose_diff_deepi2p(T_pred: torch.Tensor, T_gt: torch.Tensor) -> Tuple[float, float]:
    """
    DeepI2P-style metrics:
        T_diff = inv(T_pred) @ T_gt
        RTE = ||T_diff[:3, 3]||
        RRE = sum(abs(euler_xzy(T_diff[:3,:3], degrees=True)))
    """
    T_pred_np = T_pred.detach().cpu().numpy().astype(np.float64)
    T_gt_np = T_gt.detach().cpu().numpy().astype(np.float64)

    T_diff = np.linalg.inv(T_pred_np) @ T_gt_np

    rte = float(np.linalg.norm(T_diff[:3, 3]))

    r_diff = T_diff[:3, :3]
    r_obj = Rotation.from_matrix(r_diff)
    euler_deg = r_obj.as_euler("xzy", degrees=True)
    rre = float(np.sum(np.abs(euler_deg)))

    return rte, rre


def evaluate_pose_prediction(
    args,
    src_points: torch.Tensor,
    T_gt: torch.Tensor,
    T_pred: torch.Tensor,
) -> Tuple[float, float, float]:
    rte, rre = get_pose_diff_deepi2p(T_pred, T_gt)
    if not np.isfinite(rte) or not np.isfinite(rre):
        raise ValueError(f"Non-finite pose error: rte={rte}, rre={rre}")

    acc = 1.0 if (rte < args.acc_rte_thresh and rre < args.acc_rre_thresh) else 0.0

    return rte, rre, acc


@torch.no_grad()
def compute_pose_metric_sums(
    args,
    batch: Dict[str, Any],
    out: Dict[str, torch.Tensor],
) -> Dict[str, float]:
    """
    DeepI2P-style metrics over a batch:
        T_diff = inv(T_pred) @ T_gt
        RTE = ||T_diff[:3, 3]||
        RRE = sum(abs(euler_xzy(T_diff[:3,:3])))

    Returns:
        sum_rte, sumsq_rte, sum_rre, sumsq_rre, sum_acc, count
    """
    pred_all = out["pred_all"].detach()
    idx_ds = out["idx_ds"].long().detach()
    input_phys_all = batch["pc_points_input_phys"].detach()
    input_phys_ds_all = input_phys_all.index_select(0, idx_ds)
    offset_ds = out["offset_ds"].long().detach()
    T_cam_from_input = batch["T_cam_from_input"].detach()   # [B,4,4]
    pred_all = pred_all.to(torch.float64)
    input_phys_ds_all = input_phys_ds_all.to(torch.float64)
    T_cam_from_input = T_cam_from_input.to(torch.float64)
    pc_scale_all = batch["pc_scale"].detach().view(-1).to(torch.float64)

    sum_rte = 0.0
    sumsq_rte = 0.0
    sum_rre = 0.0
    sumsq_rre = 0.0
    sum_acc = 0.0
    count = 0

    starts_ds = [0] + offset_ds[:-1].tolist()
    ends_ds = offset_ds.tolist()

    for b, (start_ds, end_ds) in enumerate(zip(starts_ds, ends_ds)):
        min_required = 3
        if int(end_ds - start_ds) < min_required:
            continue

        sample_scale = float(pc_scale_all[b].item())
        pred_sample = pred_all[start_ds:end_ds]
        src_sample = input_phys_ds_all[start_ds:end_ds]
        pred_sample = pred_sample * sample_scale

        if (
            not torch.isfinite(pred_sample).all()
            or not torch.isfinite(src_sample).all()
        ):
            continue

        try:
            R_pred, t_pred = kabsch_rigid_transform(src_sample, pred_sample)
        except Exception:
            continue

        if not torch.isfinite(R_pred).all() or not torch.isfinite(t_pred).all():
            continue

        T_pred = torch.eye(4, device=src_sample.device, dtype=torch.float64)
        T_pred[:3, :3] = R_pred
        T_pred[:3, 3] = t_pred

        T_gt = T_cam_from_input[b]
        if not torch.isfinite(T_gt).all():
            continue

        try:
            rte, rre, acc = evaluate_pose_prediction(args, src_sample, T_gt, T_pred)
        except Exception:
            continue

        sum_rte += rte
        sumsq_rte += rte * rte
        sum_rre += rre
        sumsq_rre += rre * rre
        sum_acc += acc
        count += 1

    return {
        "sum_rte": sum_rte,
        "sumsq_rte": sumsq_rte,
        "sum_rre": sum_rre,
        "sumsq_rre": sumsq_rre,
        "sum_acc": sum_acc,
        "count": count,
    }


# =========================================================
# Train / Val
# =========================================================

def train_one_epoch(
    args,
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler: GradScaler,
    device: torch.device,
    epoch: int,
    global_step: int,
    log_txt_path=None,
) -> Tuple[Dict[str, float], int]:
    model.train()

    meter_loss = AverageMeter("loss")
    meter_rmse = AverageMeter("rmse")
    meter_ray_aux = AverageMeter("loss_ray_aux")
    meter_ray_aux_angle = AverageMeter("ray_aux_angle_deg")
    meter_rte = AverageMeter("rte")
    meter_rre = AverageMeter("rre")
    meter_acc = AverageMeter("acc")

    time_data = AverageMeter("data_time")
    time_iter = AverageMeter("iter_time")

    skipped_iters = 0
    pose_sum_rte = 0.0
    pose_sumsq_rte = 0.0
    pose_sum_rre = 0.0
    pose_sumsq_rre = 0.0
    pose_sum_acc = 0.0
    pose_count = 0

    end = time.time()

    for it, batch in enumerate(loader):
        time_data.update(time.time() - end)

        optimizer.zero_grad(set_to_none=True)
        out = None
        loss = None
        loss_dict = None
        local_oom = False
        oom_error: BaseException | None = None

        try:
            batch = move_to_device(batch, device)
            with autocast(device_type="cuda", enabled=args.amp, dtype=torch.float16):
                out = forward_model(model, batch, args)
                loss, loss_dict = compute_loss(args, batch, out)
        except RuntimeError as exc:
            if not is_out_of_memory_error(exc):
                raise
            local_oom = True
            oom_error = exc

        skip_for_oom = sync_bool_or(local_oom, device)
        if skip_for_oom:
            skipped_iters += 1
            oom_ranks = sync_true_ranks(local_oom, device)
            optimizer.zero_grad(set_to_none=True)
            batch = None
            out = None
            loss = None
            loss_dict = None
            log_oom_skip(
                stage="train-forward",
                epoch=epoch,
                iteration=it,
                device=device,
                log_txt_path=log_txt_path,
                oom_ranks=oom_ranks,
                local_error=oom_error if local_oom else None,
            )

            time_iter.update(time.time() - end)
            end = time.time()
            continue

        local_nonfinite = (not torch.isfinite(loss).all().item())
        skip_this_iter = sync_bool_or(local_nonfinite, device)

        if skip_this_iter:
            skipped_iters += 1
            msg = f"[Warn] Non-finite loss detected at epoch={epoch:03d}, iter={it:04d}. Skip this batch."
            if local_nonfinite:
                msg += f" local_loss={float(loss.detach().float().item())}"
            log_message(msg, log_txt_path)

            time_iter.update(time.time() - end)
            end = time.time()
            continue

        local_backward_oom = False
        backward_oom_error: BaseException | None = None
        try:
            if args.amp:
                scaler.scale(loss).backward()
                if args.grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
        except RuntimeError as exc:
            if not is_out_of_memory_error(exc):
                raise
            local_backward_oom = True
            backward_oom_error = exc

        if local_backward_oom:
            clear_cuda_cache_if_available(device)
            if getattr(args, "distributed", False):
                log_message(
                    (
                        f"[Warn] OOM detected during train-backward at epoch={epoch:03d}, iter={it:04d}. "
                        f"Cleared CUDA cache when available, but distributed backward OOM cannot be safely skipped. "
                        f"Re-raising. local_error={str(backward_oom_error).strip().splitlines()[0]}"
                    ),
                    log_txt_path,
                )
                raise backward_oom_error

            skipped_iters += 1
            optimizer.zero_grad(set_to_none=True)
            batch = None
            out = None
            loss = None
            loss_dict = None
            log_oom_skip(
                stage="train-backward",
                epoch=epoch,
                iteration=it,
                device=device,
                log_txt_path=log_txt_path,
                oom_ranks=[0],
                local_error=backward_oom_error,
            )

            time_iter.update(time.time() - end)
            end = time.time()
            continue

        scheduler.step()
        global_step += 1

        with torch.no_grad():
            loss_total = reduce_tensor_mean(loss_dict.get("loss_total", loss_dict["loss_mse"])).item()
            rmse = reduce_tensor_mean(loss_dict["rmse"]).item()
            pose_sums = compute_pose_metric_sums(args=args, batch=batch, out=out)

        n_pred = int(out["pred_all"].shape[0])
        meter_loss.update(loss_total, n_pred)
        meter_rmse.update(rmse, n_pred)
        ray_aux_match_count = int(loss_dict.get("ray_aux_match_count", torch.zeros((), device=device, dtype=torch.long)).detach().item())
        if ray_aux_match_count > 0:
            ray_aux_loss = float(loss_dict["loss_ray_aux"].detach().float().item())
            ray_aux_angle_deg = float(loss_dict["ray_aux_angle_deg"].detach().float().item())
            meter_ray_aux.update(ray_aux_loss, ray_aux_match_count)
            meter_ray_aux_angle.update(ray_aux_angle_deg, ray_aux_match_count)

        if pose_sums["count"] > 0:
            batch_rte_mean = pose_sums["sum_rte"] / pose_sums["count"]
            batch_rre_mean = pose_sums["sum_rre"] / pose_sums["count"]
            batch_acc_mean = pose_sums["sum_acc"] / pose_sums["count"]

            meter_rte.update(batch_rte_mean, pose_sums["count"])
            meter_rre.update(batch_rre_mean, pose_sums["count"])
            meter_acc.update(batch_acc_mean, pose_sums["count"])

            pose_sum_rte += pose_sums["sum_rte"]
            pose_sumsq_rte += pose_sums["sumsq_rte"]
            pose_sum_rre += pose_sums["sum_rre"]
            pose_sumsq_rre += pose_sums["sumsq_rre"]
            pose_sum_acc += pose_sums["sum_acc"]
            pose_count += pose_sums["count"]


        time_iter.update(time.time() - end)
        end = time.time()

        if is_main_process() and (it % args.print_freq == 0 or it == len(loader) - 1):
            lr = optimizer.param_groups[0]["lr"]
            pose_msg = ""
            if meter_rte.count > 0:
                pose_msg = (
                    f" rte={meter_rte.val:.6f} (avg={meter_rte.avg:.6f}) "
                    f"rre={meter_rre.val:.6f} (avg={meter_rre.avg:.6f}) "
                    f"acc={meter_acc.val:.6f} (avg={meter_acc.avg:.6f})"
                )
            ray_aux_msg = ""
            if meter_ray_aux.count > 0:
                ray_aux_msg = (
                    f" loss_ray_aux={meter_ray_aux.val:.6f} (avg={meter_ray_aux.avg:.6f}) "
                    f"ray_aux_angle={meter_ray_aux_angle.val:.3f}deg (avg={meter_ray_aux_angle.avg:.3f}deg)"
                )
            log_message(
                f"[Train] epoch={epoch:03d} iter={it:04d}/{len(loader):04d} "
                f"lr={lr:.6e} "
                f"loss={meter_loss.val:.6f} (avg={meter_loss.avg:.6f}) "
                f"rmse={meter_rmse.val:.6f} (avg={meter_rmse.avg:.6f})"
                f"{ray_aux_msg}"
                f"{pose_msg} "
                f"skip={skipped_iters} "
                f"data={time_data.val:.3f}s iter={time_iter.val:.3f}s",
                log_txt_path,
            )

    sum_loss, cnt_loss = sync_scalar_sum_count(meter_loss.sum, meter_loss.count, device)
    sum_rmse, cnt_rmse = sync_scalar_sum_count(meter_rmse.sum, meter_rmse.count, device)
    sum_ray_aux, cnt_ray_aux = sync_scalar_sum_count(meter_ray_aux.sum, meter_ray_aux.count, device)
    sum_ray_aux_angle, cnt_ray_aux_angle = sync_scalar_sum_count(meter_ray_aux_angle.sum, meter_ray_aux_angle.count, device)

    sum_rte, cnt_rte = sync_scalar_sum_count(pose_sum_rte, pose_count, device)
    sumsq_rte, _ = sync_scalar_sum_count(pose_sumsq_rte, pose_count, device)
    sum_rre, cnt_rre = sync_scalar_sum_count(pose_sum_rre, pose_count, device)
    sumsq_rre, _ = sync_scalar_sum_count(pose_sumsq_rre, pose_count, device)
    sum_acc, cnt_acc = sync_scalar_sum_count(pose_sum_acc, pose_count, device)

    skipped_iters = sync_int_max(skipped_iters, device)

    rte_mean, rte_std = mean_std_from_sums(sum_rte, sumsq_rte, cnt_rte)
    rre_mean, rre_std = mean_std_from_sums(sum_rre, sumsq_rre, cnt_rre)
    pose_acc = sum_acc / max(cnt_acc, 1) if cnt_acc > 0 else float("nan")

    train_stats = {
        "loss": sum_loss / max(cnt_loss, 1) if cnt_loss > 0 else float("nan"),
        "rmse": sum_rmse / max(cnt_rmse, 1) if cnt_rmse > 0 else float("nan"),
        "loss_ray_aux": sum_ray_aux / max(cnt_ray_aux, 1) if cnt_ray_aux > 0 else float("nan"),
        "ray_aux_angle_deg": sum_ray_aux_angle / max(cnt_ray_aux_angle, 1) if cnt_ray_aux_angle > 0 else float("nan"),
        "ray_aux_match_count": cnt_ray_aux,
        "rte": rte_mean,
        "rte_std": rte_std,
        "rre": rre_mean,
        "rre_std": rre_std,
        "acc": pose_acc,
        "num_pose_samples": cnt_acc,
        "lr": optimizer.param_groups[0]["lr"],
        "skipped_iters": skipped_iters,
    }
    return train_stats, global_step


@torch.no_grad()
def validate_one_epoch(
    args,
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    epoch: int,
    log_txt_path=None,
) -> Dict[str, float]:
    model.eval()

    meter_loss = AverageMeter("loss")
    meter_rmse = AverageMeter("rmse")
    meter_ray_aux = AverageMeter("loss_ray_aux")
    meter_ray_aux_angle = AverageMeter("ray_aux_angle_deg")
    meter_rte = AverageMeter("rte")
    meter_rre = AverageMeter("rre")
    meter_acc = AverageMeter("acc")
    skipped_iters = 0

    pose_sum_rte = 0.0
    pose_sumsq_rte = 0.0
    pose_sum_rre = 0.0
    pose_sumsq_rre = 0.0
    pose_sum_acc = 0.0
    pose_count = 0

    for it, batch in enumerate(loader):
        out = None
        loss_dict = None
        local_oom = False
        oom_error: BaseException | None = None

        try:
            batch = move_to_device(batch, device)
            with autocast(device_type="cuda", enabled=args.amp, dtype=torch.float16):
                out = forward_model(model, batch, args)
                _, loss_dict = compute_loss(args, batch, out)
        except RuntimeError as exc:
            if not is_out_of_memory_error(exc):
                raise
            local_oom = True
            oom_error = exc

        skip_for_oom = sync_bool_or(local_oom, device)
        if skip_for_oom:
            skipped_iters += 1
            oom_ranks = sync_true_ranks(local_oom, device)
            batch = None
            out = None
            loss_dict = None
            log_oom_skip(
                stage="val-forward",
                epoch=epoch,
                iteration=it,
                device=device,
                log_txt_path=log_txt_path,
                oom_ranks=oom_ranks,
                local_error=oom_error if local_oom else None,
            )
            continue

        local_nonfinite = (
            (not torch.isfinite(loss_dict.get("loss_total", loss_dict["loss_mse"])).all().item()) or
            (not torch.isfinite(loss_dict["rmse"]).all().item())
        )
        skip_this_iter = sync_bool_or(local_nonfinite, device)

        if skip_this_iter:
            skipped_iters += 1
            log_message(
                f"[Warn] Non-finite val metric detected at epoch={epoch:03d}, iter={it:04d}. Skip this batch.",
                log_txt_path,
            )
            continue

        loss_total = reduce_tensor_mean(loss_dict.get("loss_total", loss_dict["loss_mse"])).item()
        rmse = reduce_tensor_mean(loss_dict["rmse"]).item()

        pose_sums = compute_pose_metric_sums(args=args, batch=batch, out=out)

        n_pred = int(out["pred_all"].shape[0])
        meter_loss.update(loss_total, n_pred)
        meter_rmse.update(rmse, n_pred)
        ray_aux_match_count = int(loss_dict.get("ray_aux_match_count", torch.zeros((), device=device, dtype=torch.long)).detach().item())
        if ray_aux_match_count > 0:
            ray_aux_loss = float(loss_dict["loss_ray_aux"].detach().float().item())
            ray_aux_angle_deg = float(loss_dict["ray_aux_angle_deg"].detach().float().item())
            meter_ray_aux.update(ray_aux_loss, ray_aux_match_count)
            meter_ray_aux_angle.update(ray_aux_angle_deg, ray_aux_match_count)

        if pose_sums["count"] > 0:
            batch_rte_mean = pose_sums["sum_rte"] / pose_sums["count"]
            batch_rre_mean = pose_sums["sum_rre"] / pose_sums["count"]
            batch_acc_mean = pose_sums["sum_acc"] / pose_sums["count"]

            meter_rte.update(batch_rte_mean, pose_sums["count"])
            meter_rre.update(batch_rre_mean, pose_sums["count"])
            meter_acc.update(batch_acc_mean, pose_sums["count"])

            pose_sum_rte += pose_sums["sum_rte"]
            pose_sumsq_rte += pose_sums["sumsq_rte"]
            pose_sum_rre += pose_sums["sum_rre"]
            pose_sumsq_rre += pose_sums["sumsq_rre"]
            pose_sum_acc += pose_sums["sum_acc"]
            pose_count += pose_sums["count"]


        if is_main_process() and (it % args.print_freq == 0 or it == len(loader) - 1):
            pose_msg = ""
            if meter_rte.count > 0:
                pose_msg = (
                    f" rte={meter_rte.val:.6f} (avg={meter_rte.avg:.6f}) "
                    f"rre={meter_rre.val:.6f} (avg={meter_rre.avg:.6f}) "
                    f"acc={meter_acc.val:.6f} (avg={meter_acc.avg:.6f})"
                )
            ray_aux_msg = ""
            if meter_ray_aux.count > 0:
                ray_aux_msg = (
                    f" loss_ray_aux={meter_ray_aux.val:.6f} (avg={meter_ray_aux.avg:.6f}) "
                    f"ray_aux_angle={meter_ray_aux_angle.val:.3f}deg (avg={meter_ray_aux_angle.avg:.3f}deg)"
                )

            log_message(
                f"[Val] epoch={epoch:03d} iter={it:04d}/{len(loader):04d} "
                f"loss={meter_loss.val:.6f} (avg={meter_loss.avg:.6f}) "
                f"rmse={meter_rmse.val:.6f} (avg={meter_rmse.avg:.6f})"
                f"{ray_aux_msg}"
                f"{pose_msg} "
                f"skip={skipped_iters}",
                log_txt_path,
            )

    sum_loss, cnt_loss = sync_scalar_sum_count(meter_loss.sum, meter_loss.count, device)
    sum_rmse, cnt_rmse = sync_scalar_sum_count(meter_rmse.sum, meter_rmse.count, device)
    sum_ray_aux, cnt_ray_aux = sync_scalar_sum_count(meter_ray_aux.sum, meter_ray_aux.count, device)
    sum_ray_aux_angle, cnt_ray_aux_angle = sync_scalar_sum_count(meter_ray_aux_angle.sum, meter_ray_aux_angle.count, device)

    sum_rte, cnt_rte = sync_scalar_sum_count(pose_sum_rte, pose_count, device)
    sumsq_rte, _ = sync_scalar_sum_count(pose_sumsq_rte, pose_count, device)
    sum_rre, cnt_rre = sync_scalar_sum_count(pose_sum_rre, pose_count, device)
    sumsq_rre, _ = sync_scalar_sum_count(pose_sumsq_rre, pose_count, device)

    sum_acc, cnt_acc = sync_scalar_sum_count(pose_sum_acc, pose_count, device)
    skipped_iters = sync_int_max(skipped_iters, device)

    rte_mean, rte_std = mean_std_from_sums(sum_rte, sumsq_rte, cnt_rte)
    rre_mean, rre_std = mean_std_from_sums(sum_rre, sumsq_rre, cnt_rre)
    pose_acc = sum_acc / max(cnt_acc, 1) if cnt_acc > 0 else float("nan")

    val_stats = {
        "loss": sum_loss / max(cnt_loss, 1) if cnt_loss > 0 else float("nan"),
        "rmse": sum_rmse / max(cnt_rmse, 1) if cnt_rmse > 0 else float("nan"),
        "loss_ray_aux": sum_ray_aux / max(cnt_ray_aux, 1) if cnt_ray_aux > 0 else float("nan"),
        "ray_aux_angle_deg": sum_ray_aux_angle / max(cnt_ray_aux_angle, 1) if cnt_ray_aux_angle > 0 else float("nan"),
        "ray_aux_match_count": cnt_ray_aux,
        "rte": rte_mean,
        "rte_std": rte_std,
        "rre": rre_mean,
        "rre_std": rre_std,
        "acc": pose_acc,
        "num_pose_samples": cnt_acc,
        "skipped_iters": skipped_iters,
    }

    if is_main_process():
        ray_aux_summary_msg = ""
        if val_stats["ray_aux_match_count"] > 0:
            ray_aux_summary_msg = (
                f" loss_ray_aux={val_stats['loss_ray_aux']:.6f} "
                f"ray_aux_angle={val_stats['ray_aux_angle_deg']:.3f}deg "
                f"ray_aux_n={val_stats['ray_aux_match_count']}"
            )
        log_message(
            f"[Val][Summary] epoch={epoch:03d} "
            f"loss={val_stats['loss']:.6f} "
            f"rmse={val_stats['rmse']:.6f} "
            f"{ray_aux_summary_msg} "
            f"rte={val_stats['rte']:.6f}±{val_stats['rte_std']:.6f} "
            f"rre={val_stats['rre']:.6f}±{val_stats['rre_std']:.6f} "
            f"acc={val_stats['acc']:.6f} "
            f"pose_n={val_stats['num_pose_samples']} "
            f"skip={val_stats['skipped_iters']}",
            log_txt_path,
        )

    return val_stats


# =========================================================
# Main
# =========================================================

def save_args(args, save_dir: Path):
    if not is_main_process():
        return
    save_dir.mkdir(parents=True, exist_ok=True)
    with open(save_dir / "args.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)


def save_effective_config(config_dict: dict[str, Any], save_dir: Path):
    if not is_main_process():
        return
    save_dir.mkdir(parents=True, exist_ok=True)
    with open(save_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config_dict, f, indent=2, ensure_ascii=False)


def flatten_config_sections(config_dict: dict[str, Any]) -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for value in config_dict.values():
        if isinstance(value, dict):
            flat.update(value)
    return flat


def resolve_config_module_name(config_value: str | None) -> str:
    return str(resolve_config_path(config_value))


def load_config_definition(config_value: str | None, options=None) -> tuple[dict[str, Any], dict[str, Any], str]:
    config = load_config(config_value, options=options)
    return config, flatten_config_sections(config), str(resolve_config_path(config_value))


def build_effective_config(args) -> dict[str, Any]:
    effective: dict[str, Any] = {}
    for section_name, section_defaults in BASE_CONFIG.items():
        if not isinstance(section_defaults, dict):
            continue
        section_values: dict[str, Any] = {}
        for key in section_defaults:
            if hasattr(args, key):
                section_values[key] = getattr(args, key)
        effective[section_name] = section_values

    effective.setdefault("runtime", {})
    effective["runtime"]["config"] = getattr(args, "config", "")
    effective["runtime"]["config_module"] = getattr(args, "config_module", "")
    effective.setdefault('dataset', {})['resolved_data_path'] = getattr(args, 'resolved_data_path', '')
    return effective


def build_bootstrap_parser():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", type=str, default="nuscenes")
    parser.add_argument("--options", nargs="+", default=None, help="Config overrides: section.key=value")
    return parser


def build_parser(defaults: dict[str, Any] | None = None):
    defaults = defaults or flatten_config_sections(BASE_CONFIG)
    parser = argparse.ArgumentParser("Train P2I")
    parser.set_defaults(**defaults)

    # -----------------------------------------------------
    # paths
    # -----------------------------------------------------
    parser.add_argument("--config", type=str, default=defaults.get("config", "nuscenes"))
    parser.add_argument("--options", nargs="+", default=None, help="Config overrides: section.key=value")
    parser.add_argument("--data_path", type=str, default=defaults.get("data_path", ""))
    parser.add_argument('--train_point_limit', type=int, default=defaults.get('train_point_limit', 0),
                        help='Maximum random points before voxelization; 0 keeps all points.')
    parser.add_argument('--val_point_limit', type=int, default=defaults.get('val_point_limit', 0),
                        help='Validation point limit before voxelization; 0 keeps all points.')
    parser.add_argument("--exp_dir", type=str, default=defaults.get("exp_dir", ""))
    parser.add_argument("--exp_base_dir", type=str, default=defaults.get("exp_base_dir", os.environ.get("P2I_RUNS_DIR", "runs")))
    parser.add_argument("--exp_name", type=str, default=defaults.get("exp_name", "p2i"))
    parser.add_argument("--resume", type=str, default=defaults.get("resume", ""))
    parser.add_argument("--auto_resume", type=str2bool, nargs="?", const=True, default=bool(defaults.get("auto_resume", False)))
    parser.add_argument("--eval_only", type=str2bool, nargs="?", const=True, default=bool(defaults.get("eval_only", False)))

    # -----------------------------------------------------
    # train
    # -----------------------------------------------------
    parser.add_argument("--epochs", type=int, default=defaults.get("epochs", 100))
    parser.add_argument("--batch_size", type=int, default=defaults.get("batch_size", 12))
    parser.add_argument("--num_workers", type=int, default=defaults.get("num_workers", 4))
    parser.add_argument("--seed", type=int, default=defaults.get("seed", 3407))
    parser.add_argument("--amp", type=str2bool, nargs="?", const=True, default=bool(defaults.get("amp", True)))
    parser.add_argument("--grad_clip", type=float, default=defaults.get("grad_clip", 0.0))
    parser.add_argument("--print_freq", type=int, default=defaults.get("print_freq", 1))
    parser.add_argument("--ray_angle_loss_weight", type=float, default=defaults.get("ray_angle_loss_weight", 0.0))

    # -----------------------------------------------------
    # pose metric thresholds
    # -----------------------------------------------------
    parser.add_argument("--acc_rte_thresh", type=float, default=defaults.get("acc_rte_thresh", 2.0))
    parser.add_argument("--acc_rre_thresh", type=float, default=defaults.get("acc_rre_thresh", 5.0))

    # -----------------------------------------------------
    # optimizer / scheduler
    # -----------------------------------------------------
    parser.add_argument("--optimizer", type=str, default=defaults.get("optimizer", "adamw"), choices=["adam", "adamw", "sgd"])
    parser.add_argument("--lr", type=float, default=defaults.get("lr", 1e-4))
    parser.add_argument('--dino_lr_scale', type=float, default=defaults.get('dino_lr_scale', 1.0))
    parser.add_argument("--weight_decay", type=float, default=defaults.get("weight_decay", 1e-4))
    parser.add_argument("--warmup_steps", type=int, default=defaults.get("warmup_steps", 1000))
    parser.add_argument("--min_lr_ratio", type=float, default=defaults.get("min_lr_ratio", 0.01))
    parser.add_argument("--warmup_start_ratio", type=float, default=defaults.get("warmup_start_ratio", 0.1))

    # -----------------------------------------------------
    # model
    # -----------------------------------------------------
    parser.add_argument("--base_channels", type=int, default=defaults.get("base_channels", 512))
    parser.add_argument('--point_in_channels', type=int, choices=(4, 7),
                        default=defaults.get('point_in_channels', 7),
                        help='Point features: 4=XYZ+intensity, 7=XYZ+intensity+normals.')
    parser.add_argument("--nhead", type=int, default=defaults.get("nhead", 8))
    parser.add_argument("--dim_feedforward", type=int, default=defaults.get("dim_feedforward", 512))
    parser.add_argument("--transformer_layers", type=int, default=defaults.get("transformer_layers", 12))
    parser.add_argument("--dropout", type=float, default=defaults.get("dropout", 0.1))
    parser.add_argument("--dec_hidden_dim", type=int, default=defaults.get("dec_hidden_dim", 256))
    parser.add_argument(
        "--point_voxel_size",
        type=float,
        default=defaults.get(
            "point_voxel_size",
            defaults.get(
                "voxel_size_in",
                float(defaults.get("voxel_grid_downsample_size", 0.1)) / max(float(defaults.get("pc_scale", 150.0)), 1e-8),
            ),
        ),
    )
    parser.add_argument("--voxel_size_in", type=float, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--fps_n", type=int, default=defaults.get("fps_n", 1500))
    parser.add_argument("--fps_source", choices=("sparse", "input"), default=defaults.get("fps_source", "sparse"))
    parser.add_argument("--sparse_downsample_stages", type=int, choices=(3, 4),
                        default=defaults.get("sparse_downsample_stages", 4),
                        help="Number of stride-2 encoder stages (3: stride8; 4: stride16).")
    parser.add_argument("--image_pretrained", type=str2bool, nargs="?", const=True, default=bool(defaults.get("image_pretrained", True)))
    parser.add_argument("--dino_model_name", type=str, default=defaults.get("dino_model_name", "vit_small_patch14_dinov2.lvd142m"))
    parser.add_argument("--dino_checkpoint", type=str, default=defaults.get("dino_checkpoint", os.environ.get("P2I_DINO_CHECKPOINT_PATH", "checkpoints/dinov2_vits14.bin")))
    parser.add_argument("--dino_freeze_backbone", type=str2bool, nargs="?", const=True, default=bool(defaults.get("dino_freeze_backbone", False)))
    parser.add_argument('--dino_trainable_blocks', type=int, default=defaults.get('dino_trainable_blocks', -1),
                        help='-1: use full/frozen switch; 0: freeze DINO; N>0: train last N blocks and final norm.')
    parser.add_argument("--use_dino_ray_encoding", type=str2bool, nargs="?", const=True, default=bool(defaults.get("use_dino_ray_encoding", True)))
    parser.add_argument("--dino_ray_encoding_dim", type=int, default=defaults.get("dino_ray_encoding_dim", 128))
    parser.add_argument("--use_point_abs_encoding", type=str2bool, nargs="?", const=True, default=bool(defaults.get("use_point_abs_encoding", True)))
    parser.add_argument("--point_abs_encoding_dim", type=int, default=defaults.get("point_abs_encoding_dim", 128))
    parser.add_argument("--point_position_center", choices=["input", "fps"], default=defaults.get("point_position_center", "input"))

    # -----------------------------------------------------
    # dataset args
    # -----------------------------------------------------
    parser.add_argument("--img_H", type=int, default=defaults.get("img_H", 160))
    parser.add_argument("--img_W", type=int, default=defaults.get("img_W", 512))
    parser.add_argument("--img_input_mode", type=str, default=defaults.get("img_input_mode", "rgb_ray"), choices=["rgb", "rgb_ray"])
    parser.add_argument(
        "--point_aug_transform_mode",
        type=str,
        default=defaults.get("point_aug_transform_mode", "center"),
        choices=["center", "camera_origin"],
    )
    parser.add_argument(
        "--camera_origin_input_frame",
        type=str,
        default=defaults.get("camera_origin_input_frame", "camera"),
        choices=["camera", "pc"],
    )
    parser.add_argument("--voxel_grid_downsample_size", type=float, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--pc_scale", type=float, default=defaults.get("pc_scale", 150.0))
    parser.add_argument('--intensity_divisor', type=float, default=defaults.get('intensity_divisor', 1.0),
                        help='1 preserves intensity; otherwise divide and clip to [0,1] in train/eval.')
    parser.add_argument(
        "--nuscenes_use_identity_extrinsics",
        type=str2bool,
        nargs="?",
        const=True,
        default=bool(defaults.get("nuscenes_use_identity_extrinsics", False)),
    )

    parser.add_argument("--train_P_tx_amplitude", type=float, default=defaults.get("train_P_tx_amplitude", 0.0))
    parser.add_argument("--train_P_ty_amplitude", type=float, default=defaults.get("train_P_ty_amplitude", 0.0))
    parser.add_argument("--train_P_tz_amplitude", type=float, default=defaults.get("train_P_tz_amplitude", 0.0))
    parser.add_argument("--train_P_Rx_amplitude", type=float, default=defaults.get("train_P_Rx_amplitude", 0.0))
    parser.add_argument("--train_P_Ry_amplitude", type=float, default=defaults.get("train_P_Ry_amplitude", 2.0 * math.pi))
    parser.add_argument("--train_P_Rz_amplitude", type=float, default=defaults.get("train_P_Rz_amplitude", 0.0))

    parser.add_argument("--val_P_tx_amplitude", type=float, default=defaults.get("val_P_tx_amplitude", 0.0))
    parser.add_argument("--val_P_ty_amplitude", type=float, default=defaults.get("val_P_ty_amplitude", 0.0))
    parser.add_argument("--val_P_tz_amplitude", type=float, default=defaults.get("val_P_tz_amplitude", 0.0))
    parser.add_argument("--val_P_Rx_amplitude", type=float, default=defaults.get("val_P_Rx_amplitude", 0.0))
    parser.add_argument("--val_P_Ry_amplitude", type=float, default=defaults.get("val_P_Ry_amplitude", 2.0 * math.pi))
    parser.add_argument("--val_P_Rz_amplitude", type=float, default=defaults.get("val_P_Rz_amplitude", 0.0))

    return parser


def canonicalize_voxel_size_args(args):
    pc_scale = float(getattr(args, "pc_scale", 1.0) or 1.0)
    point_voxel_size = float(getattr(args, "point_voxel_size", 0.0) or 0.0)

    legacy_model_voxel_size = getattr(args, "voxel_size_in", None)
    if legacy_model_voxel_size is not None:
        point_voxel_size = float(legacy_model_voxel_size)
    else:
        legacy_dataset_voxel_size = getattr(args, "voxel_grid_downsample_size", None)
        if legacy_dataset_voxel_size is not None:
            point_voxel_size = float(legacy_dataset_voxel_size) / max(pc_scale, 1e-8)

    if point_voxel_size <= 0.0:
        raise ValueError(f"point_voxel_size must be positive, got {point_voxel_size}")

    args.point_voxel_size = point_voxel_size
    args.voxel_size_in = point_voxel_size
    args.voxel_grid_downsample_size = point_voxel_size * pc_scale
    return args


def main():
    bootstrap_args, _ = build_bootstrap_parser().parse_known_args()
    _, config_defaults, config_module_name = load_config_definition(bootstrap_args.config, bootstrap_args.options)
    config_defaults["config"] = bootstrap_args.config

    parser = build_parser(config_defaults)
    args = parser.parse_args()
    args.config_module = config_module_name
    args = canonicalize_voxel_size_args(args)

    # Resolve before CUDA/distributed setup so incomplete data fail immediately.
    args.resolved_data_path = resolve_data_path(args)
    if int(os.environ.get('RANK', '0')) == 0:
        print(f'Dataset: {args.dataset_type}, path={args.resolved_data_path}', flush=True)

    args = init_distributed_mode(args)
    device = torch.device(args.device)

    seed_everything(args.seed, deterministic=False, benchmark=True)

    exp_dir, ckpt_dir, log_dir, txt_log_path, csv_log_path = resolve_experiment_paths(args)

    if is_main_process():
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        log_dir.mkdir(parents=True, exist_ok=True)

    save_args(args, exp_dir)
    save_effective_config(build_effective_config(args), exp_dir)
    save_python_source_snapshot(exp_dir=exp_dir)

    # -------------------------
    # datasets / loaders
    # -------------------------
    train_dataset = build_dataset(args, mode="train")
    val_dataset = build_dataset(args, mode="val")

    train_loader, train_sampler = build_dataloader(args, train_dataset, training=True)
    val_loader, _ = build_dataloader(args, val_dataset, training=False)

    # -------------------------
    # model
    # -------------------------
    model = build_model(args).to(device)

    if is_main_process():
        log_message(f"Experiment dir: {exp_dir}", txt_log_path)
        log_message(f"Config module: {args.config_module}", txt_log_path)
        log_message(f"Train txt log: {txt_log_path}", txt_log_path)
        log_message(f"Epoch csv log: {csv_log_path}", txt_log_path)
        log_message(model.__class__.__name__, txt_log_path)
        log_message(f"Trainable params: {count_parameters(model, trainable_only=True):,}", txt_log_path)
        log_message(format_acc_threshold_message(args), txt_log_path)

    if args.distributed:
        model = DDP(
            model,
            device_ids=[args.local_rank] if device.type == "cuda" else None,
            output_device=args.local_rank if device.type == "cuda" else None,
            find_unused_parameters=False,
        )

    # -------------------------
    # optimizer / scheduler
    # -------------------------
    optimizer = create_optimizer(
        model=model,
        lr=args.lr,
        weight_decay=args.weight_decay,
        optimizer_name=args.optimizer,
        dino_lr_scale=args.dino_lr_scale,
    )
    for index, group in enumerate(optimizer.param_groups):
        log_message(
            f"Optimizer group {group.get('name', index)}: lr={group['lr']:.6e}, "
            f"parameters={sum(p.numel() for p in group['params']):,}",
            txt_log_path,
        )

    total_steps = args.epochs * len(train_loader)
    scheduler = create_scheduler(
        optimizer=optimizer,
        total_steps=total_steps,
        warmup_steps=args.warmup_steps,
        min_lr_ratio=args.min_lr_ratio,
        warmup_start_ratio=args.warmup_start_ratio,
    )

    scaler = GradScaler(enabled=args.amp)

    # -------------------------
    # resume
    # -------------------------
    start_epoch = 0
    global_step = 0
    best_val_acc = float("-inf")

    resume_path = ""
    if args.resume:
        resume_path = args.resume
    elif args.auto_resume:
        last_ckpt = ckpt_dir / "last.pth"
        if last_ckpt.exists():
            resume_path = str(last_ckpt)

    if resume_path:
        info = load_checkpoint(
            ckpt_path=resume_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            map_location="cpu",
            strict=True,
            load_optimizer=True,
            load_scheduler=True,
            load_scaler=True,
        )
        ckpt = info["checkpoint"]
        start_epoch = 0 if ckpt.get("epoch") is None else int(ckpt["epoch"]) + 1
        global_step = 0 if ckpt.get("step") is None else int(ckpt["step"])
        best_val_acc = ckpt.get("best_metric", float("-inf"))

        if is_main_process():
            log_message(f"Resumed from: {resume_path}", txt_log_path)
            log_message(
                f"start_epoch={start_epoch}, global_step={global_step}, best_val_acc={best_val_acc}",
                txt_log_path,
            )

    barrier()

    # -------------------------
    # eval only
    # -------------------------
    if args.eval_only:
        train_stats = make_empty_train_stats()

        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.empty_cache()

        val_stats = validate_one_epoch(
            args=args,
            model=model,
            loader=val_loader,
            device=device,
            epoch=start_epoch,
            log_txt_path=txt_log_path,
        )

        append_epoch_csv(
            csv_log_path,
            {
                "epoch": start_epoch,
                "global_step": global_step,
                "lr": train_stats["lr"],

                **build_pose_csv_entries("train_", train_stats),
                **build_pose_csv_entries("val_", val_stats),

                "best_val_acc": best_val_acc,
            },
        )

        if is_main_process():
            log_message(
                f"[EvalOnly] "
                f"val_loss={val_stats['loss']:.6f} "
                f"val_rmse={val_stats['rmse']:.6f} "
                f"val_rte={val_stats['rte']:.6f}±{val_stats['rte_std']:.6f} "
                f"val_rre={val_stats['rre']:.6f}±{val_stats['rre_std']:.6f} "
                f"val_acc={val_stats['acc']:.6f} "
                f"val_pose_n={val_stats['num_pose_samples']} "
                f"val_skip={val_stats['skipped_iters']}",
                txt_log_path,
            )

        barrier()
        cleanup_distributed()
        return

    # -------------------------
    # train loop
    # -------------------------
    for epoch in range(start_epoch, args.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        train_stats, global_step = train_one_epoch(
            args=args,
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            device=device,
            epoch=epoch,
            global_step=global_step,
            log_txt_path=txt_log_path,
        )

        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.empty_cache()

        val_stats = validate_one_epoch(
            args=args,
            model=model,
            loader=val_loader,
            device=device,
            epoch=epoch,
            log_txt_path=txt_log_path,
        )

        # Update first so last.pth and best.pth record the same best-so-far ACC.
        improved = math.isfinite(val_stats["acc"]) and val_stats["acc"] > best_val_acc
        if improved:
            best_val_acc = val_stats["acc"]

        # Save the latest resumable training checkpoint.
        save_last_checkpoint(
            ckpt_dir=ckpt_dir,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            epoch=epoch,
            step=global_step,
            best_metric=best_val_acc,
            args=args,
            extra={
                "train_stats": train_stats,
                "val_stats": val_stats,
            },
        )

        # save best by ACC
        if improved:
            save_best_checkpoint(
                ckpt_dir=ckpt_dir,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                epoch=epoch,
                step=global_step,
                best_metric=best_val_acc,
                args=args,
                extra={
                    "train_stats": train_stats,
                    "val_stats": val_stats,
                },
            )

        append_epoch_csv(
            csv_log_path,
            {
                "epoch": epoch,
                "global_step": global_step,
                "lr": train_stats["lr"],

                **build_pose_csv_entries("train_", train_stats),
                **build_pose_csv_entries("val_", val_stats),

                "best_val_acc": best_val_acc,
            },
        )

        if is_main_process():
            log_message(
                f"[Epoch {epoch:03d}] "
                f"train_loss={train_stats['loss']:.6f} "
                f"train_rmse={train_stats['rmse']:.6f} "
                f"train_rte={train_stats['rte']:.6f}±{train_stats['rte_std']:.6f} "
                f"train_rre={train_stats['rre']:.6f}±{train_stats['rre_std']:.6f} "
                f"train_acc={train_stats['acc']:.6f} "
                f"train_pose_n={train_stats['num_pose_samples']} "
                f"train_skip={train_stats['skipped_iters']} "
                f"val_loss={val_stats['loss']:.6f} "
                f"val_rmse={val_stats['rmse']:.6f} "
                f"val_rte={val_stats['rte']:.6f}±{val_stats['rte_std']:.6f} "
                f"val_rre={val_stats['rre']:.6f}±{val_stats['rre_std']:.6f} "
                f"val_acc={val_stats['acc']:.6f} "
                f"val_pose_n={val_stats['num_pose_samples']} "
                f"val_skip={val_stats['skipped_iters']} "
                f"best_val_acc={best_val_acc:.6f}",
                txt_log_path,
            )

    barrier()
    cleanup_distributed()


if __name__ == "__main__":
    main()
