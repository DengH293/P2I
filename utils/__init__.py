import math
import os
import csv

import random
from pathlib import Path
from typing import Any, Dict, Optional, Union, Tuple

import numpy as np
import torch
import torch.distributed as dist


# =========================================================
# Logging / Sync helpers
# =========================================================

def reduce_tensor_mean(x: torch.Tensor) -> torch.Tensor:
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        return x
    y = x.detach().clone()
    torch.distributed.all_reduce(y, op=torch.distributed.ReduceOp.SUM)
    y /= torch.distributed.get_world_size()
    return y


def sync_scalar_sum_count(sum_val: float, count_val: int, device: torch.device) -> Tuple[float, int]:
    """Synchronize sum and count across distributed ranks."""
    t = torch.tensor([sum_val, float(count_val)], device=device, dtype=torch.float64)
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.SUM)
    return float(t[0].item()), int(t[1].item())


def sync_bool_or(flag: bool, device: torch.device) -> bool:
    """Return True on all ranks if any rank has flag=True (used to skip batches consistently under DDP)."""
    t = torch.tensor([1 if flag else 0], device=device, dtype=torch.int32)
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MAX)
    return bool(t.item())


def sync_int_max(x: int, device: torch.device) -> int:
    """Return the maximum integer value across distributed ranks."""
    t = torch.tensor([x], device=device, dtype=torch.long)
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MAX)
    return int(t.item())


def resolve_experiment_paths(args):
    """
    Resolve experiment directory paths:
    1) Use --exp_dir if explicitly provided.
    2) Otherwise use --exp_base_dir / --exp_name.
    """
    if getattr(args, "exp_dir", ""):
        exp_dir = Path(args.exp_dir)
    else:
        exp_dir = Path(args.exp_base_dir) / args.exp_name

    ckpt_dir = exp_dir / "checkpoints"
    log_dir = exp_dir / "logs"
    txt_log_path = log_dir / "train.log"
    csv_log_path = log_dir / "epoch_metrics.csv"

    return exp_dir, ckpt_dir, log_dir, txt_log_path, csv_log_path


def log_message(msg: str, log_txt_path=None):
    """Print message on the main process and optionally append to a log file."""
    if not is_main_process():
        return

    print(msg, flush=True)

    if log_txt_path is not None:
        log_txt_path = Path(log_txt_path)
        log_txt_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_txt_path, "a", encoding="utf-8") as f:
            f.write(msg + "\n")


def append_epoch_csv(csv_path: Path, row: Dict[str, Any]):
    """Append one epoch's metrics as a row in the CSV log."""
    if not is_main_process():
        return

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = (not csv_path.exists()) or (csv_path.stat().st_size == 0)
    fieldnames = list(row.keys())
    if not write_header:
        with open(csv_path, newline="", encoding="utf-8") as f:
            fieldnames = next(csv.reader(f))
        missing = set(row) - set(fieldnames)
        if missing:
            raise ValueError(f"New metric columns {sorted(missing)} require a new CSV: {csv_path}")

    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        # Preserve existing column order when resuming into an existing CSV.
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
        
# =========================================================
# DDP utilities
# =========================================================

def is_dist_avail_and_initialized() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_world_size() -> int:
    if not is_dist_avail_and_initialized():
        return 1
    return dist.get_world_size()


def get_rank() -> int:
    if not is_dist_avail_and_initialized():
        return 0
    return dist.get_rank()


def is_main_process() -> bool:
    return get_rank() == 0


def barrier() -> None:
    if is_dist_avail_and_initialized():
        dist.barrier()


def cleanup_distributed() -> None:
    if is_dist_avail_and_initialized():
        dist.destroy_process_group()


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    return model.module if hasattr(model, "module") else model


def init_distributed_mode(args) -> Any:
    """
    Initialize single-GPU or torchrun distributed execution and populate
    args.distributed, args.rank, args.world_size, args.local_rank, and args.device.
    """
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        args.rank = int(os.environ["RANK"])
        args.world_size = int(os.environ["WORLD_SIZE"])
        args.local_rank = int(os.environ.get("LOCAL_RANK", 0))
        args.distributed = args.world_size > 1
    else:
        args.rank = 0
        args.world_size = 1
        args.local_rank = 0
        args.distributed = False

    if torch.cuda.is_available():
        torch.cuda.set_device(args.local_rank)
        args.device = f"cuda:{args.local_rank}"
        backend = "nccl"
    else:
        args.device = "cpu"
        backend = "gloo"

    if args.distributed:
        dist.init_process_group(
            backend=backend,
            init_method="env://",
            world_size=args.world_size,
            rank=args.rank,
        )
        barrier()

    if is_main_process():
        print(
            f"[DDP] distributed={args.distributed}, rank={args.rank}, "
            f"world_size={args.world_size}, local_rank={args.local_rank}, device={args.device}"
        )

    return args


# =========================================================
# Reproducibility utilities
# =========================================================

def seed_everything(
    seed: int,
    deterministic: bool = False,
    benchmark: bool = False,
    rank_shift: bool = True,
) -> int:
    """
    Seed Python, NumPy, and PyTorch RNGs. When rank_shift=True, each rank uses
    seed + rank so data augmentations differ across distributed workers.
    """
    rank = get_rank() if rank_shift else 0
    final_seed = int(seed) + int(rank)

    random.seed(final_seed)
    np.random.seed(final_seed)
    torch.manual_seed(final_seed)
    torch.cuda.manual_seed(final_seed)
    torch.cuda.manual_seed_all(final_seed)

    os.environ["PYTHONHASHSEED"] = str(final_seed)

    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = benchmark

    if deterministic:
        try:
            torch.use_deterministic_algorithms(True)
        except Exception:
            pass

    return final_seed


# =========================================================
# Training helpers
# =========================================================

class AverageMeter:
    def __init__(self, name: str = "meter"):
        self.name = name
        self.reset()

    def reset(self) -> None:
        self.val = 0.0
        self.sum = 0.0
        self.count = 0
        self.avg = 0.0

    def update(self, value: float, n: int = 1) -> None:
        self.val = float(value)
        self.sum += float(value) * n
        self.count += n
        self.avg = self.sum / max(self.count, 1)

    def __repr__(self) -> str:
        return f"{self.name}: val={self.val:.6f}, avg={self.avg:.6f}"


def count_parameters(model: torch.nn.Module, trainable_only: bool = True) -> int:
    model = unwrap_model(model)
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def move_to_device(batch: Any, device: Union[str, torch.device]) -> Any:
    """Recursively move tensors in a batch structure to the target device."""
    if torch.is_tensor(batch):
        return batch.to(device, non_blocking=True)
    if isinstance(batch, dict):
        return {k: move_to_device(v, device) for k, v in batch.items()}
    if isinstance(batch, list):
        return [move_to_device(v, device) for v in batch]
    if isinstance(batch, tuple):
        return tuple(move_to_device(v, device) for v in batch)
    return batch


# =========================================================
# Step-based Warmup + Cosine Scheduler (warning-free)
# =========================================================

class WarmupCosineScheduler:
    """
    Step-based linear warmup + cosine decay scheduler that updates
    optimizer.param_groups directly.

    Usage:
        scheduler = WarmupCosineScheduler(
            optimizer,
            warmup_steps=1000,
            total_steps=100000,
            min_lr_ratio=0.01,
            warmup_start_ratio=0.1,
        )

        for step, batch in enumerate(loader):
            ...
            optimizer.step()
            scheduler.step()

    Notes:
    - Call scheduler.step() after optimizer.step().
    - last_step starts at -1 and becomes 0 after the first step().
    - At step == total_steps - 1, lr reaches min_lr_ratio * base_lr.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_steps: int,
        total_steps: int,
        min_lr_ratio: float = 0.0,
        warmup_start_ratio: float = 0.0,
    ) -> None:
        if total_steps <= 0:
            raise ValueError(f"total_steps must be > 0, got {total_steps}")
        if warmup_steps < 0:
            raise ValueError(f"warmup_steps must be >= 0, got {warmup_steps}")
        if warmup_steps > total_steps:
            raise ValueError(
                f"warmup_steps must be <= total_steps, got warmup_steps={warmup_steps}, total_steps={total_steps}"
            )
        if not (0.0 <= min_lr_ratio <= 1.0):
            raise ValueError(f"min_lr_ratio must be in [0, 1], got {min_lr_ratio}")
        if not (0.0 <= warmup_start_ratio <= 1.0):
            raise ValueError(f"warmup_start_ratio must be in [0, 1], got {warmup_start_ratio}")

        self.optimizer = optimizer
        self.warmup_steps = int(warmup_steps)
        self.total_steps = int(total_steps)
        self.min_lr_ratio = float(min_lr_ratio)
        self.warmup_start_ratio = float(warmup_start_ratio)

        self.base_lrs = [group["lr"] for group in optimizer.param_groups]
        self.last_step = -1
        self._last_lr = list(self.base_lrs)

    def _compute_lr_ratio(self, step: int) -> float:
        # warmup
        if self.warmup_steps > 0 and step < self.warmup_steps:
            if self.warmup_steps == 1:
                return 1.0
            alpha = step / float(self.warmup_steps - 1)
            return self.warmup_start_ratio + alpha * (1.0 - self.warmup_start_ratio)

        # cosine
        if self.total_steps == self.warmup_steps:
            return self.min_lr_ratio

        cosine_steps = self.total_steps - self.warmup_steps
        cosine_step = min(max(step - self.warmup_steps, 0), cosine_steps - 1)

        progress = cosine_step / float(max(cosine_steps - 1, 1))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.min_lr_ratio + (1.0 - self.min_lr_ratio) * cosine

    def get_lr(self, step: Optional[int] = None):
        if step is None:
            step = self.last_step
        ratio = self._compute_lr_ratio(step)
        return [base_lr * ratio for base_lr in self.base_lrs]

    def get_last_lr(self):
        return list(self._last_lr)

    def step(self, step: Optional[int] = None):
        if step is None:
            self.last_step += 1
        else:
            self.last_step = int(step)

        lrs = self.get_lr(self.last_step)
        for param_group, lr in zip(self.optimizer.param_groups, lrs):
            param_group["lr"] = lr

        self._last_lr = lrs
        return lrs

    def state_dict(self) -> Dict[str, Any]:
        return {
            "warmup_steps": self.warmup_steps,
            "total_steps": self.total_steps,
            "min_lr_ratio": self.min_lr_ratio,
            "warmup_start_ratio": self.warmup_start_ratio,
            "base_lrs": self.base_lrs,
            "last_step": self.last_step,
            "_last_lr": self._last_lr,
        }

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        self.warmup_steps = int(state_dict["warmup_steps"])
        self.total_steps = int(state_dict["total_steps"])
        self.min_lr_ratio = float(state_dict["min_lr_ratio"])
        self.warmup_start_ratio = float(state_dict["warmup_start_ratio"])
        self.base_lrs = list(state_dict["base_lrs"])
        self.last_step = int(state_dict["last_step"])
        self._last_lr = list(state_dict["_last_lr"])

        # Restore optimizer learning rates to match the resumed step.
        for param_group, lr in zip(self.optimizer.param_groups, self._last_lr):
            param_group["lr"] = lr


# =========================================================
# Checkpoint utilities
# =========================================================

def ensure_dir(path: Union[str, Path]) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_on_master(*args, **kwargs):
    if is_main_process():
        torch.save(*args, **kwargs)


def save_checkpoint(
    save_path: Union[str, Path],
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    scaler: Optional[torch.cuda.amp.GradScaler] = None,
    epoch: Optional[int] = None,
    step: Optional[int] = None,
    best_metric: Optional[float] = None,
    args: Optional[Any] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    save_path = Path(save_path)
    ensure_dir(save_path.parent)

    ckpt = {
        "model": unwrap_model(model).state_dict(),
        "epoch": epoch,
        "step": step,
        "best_metric": best_metric,
    }

    if optimizer is not None:
        ckpt["optimizer"] = optimizer.state_dict()
    if scheduler is not None and hasattr(scheduler, "state_dict"):
        ckpt["scheduler"] = scheduler.state_dict()
    if scaler is not None:
        ckpt["scaler"] = scaler.state_dict()
    if args is not None:
        ckpt["args"] = args
    if extra is not None:
        ckpt["extra"] = extra

    save_on_master(ckpt, save_path)


def read_checkpoint(path, map_location="cpu"):
    """Load model state_dicts or training checkpoints."""
    from argparse import Namespace
    from types import SimpleNamespace
    with torch.serialization.safe_globals([Namespace, SimpleNamespace]):
        return torch.load(path, map_location=map_location, weights_only=True)


def load_checkpoint(
    ckpt_path: Union[str, Path],
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    scaler: Optional[torch.cuda.amp.GradScaler] = None,
    map_location: Union[str, torch.device] = "cpu",
    strict: bool = True,
    load_optimizer: bool = True,
    load_scheduler: bool = True,
    load_scaler: bool = True,
) -> Dict[str, Any]:
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    checkpoint = read_checkpoint(ckpt_path, map_location=map_location)

    missing_keys, unexpected_keys = unwrap_model(model).load_state_dict(
        checkpoint["model"], strict=strict
    )

    if optimizer is not None and load_optimizer and "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])

    if scheduler is not None and load_scheduler and "scheduler" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler"])

    if scaler is not None and load_scaler and "scaler" in checkpoint:
        scaler.load_state_dict(checkpoint["scaler"])

    return {
        "checkpoint": checkpoint,
        "missing_keys": missing_keys,
        "unexpected_keys": unexpected_keys,
        "epoch": checkpoint.get("epoch", None),
        "step": checkpoint.get("step", None),
        "best_metric": checkpoint.get("best_metric", None),
    }


def save_best_checkpoint(
    ckpt_dir: Union[str, Path],
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    scaler: Optional[torch.cuda.amp.GradScaler] = None,
    epoch: Optional[int] = None,
    step: Optional[int] = None,
    best_metric: Optional[float] = None,
    args: Optional[Any] = None,
    extra: Optional[Dict[str, Any]] = None,
    filename: str = "best.pth",
) -> Path:
    ckpt_dir = ensure_dir(ckpt_dir)
    save_path = ckpt_dir / filename
    save_checkpoint(
        save_path=save_path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        epoch=epoch,
        step=step,
        best_metric=best_metric,
        args=args,
        extra=extra,
    )
    return save_path


def save_last_checkpoint(
    ckpt_dir: Union[str, Path],
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    scaler: Optional[torch.cuda.amp.GradScaler] = None,
    epoch: Optional[int] = None,
    step: Optional[int] = None,
    best_metric: Optional[float] = None,
    args: Optional[Any] = None,
    extra: Optional[Dict[str, Any]] = None,
    filename: str = "last.pth",
) -> Path:
    ckpt_dir = ensure_dir(ckpt_dir)
    save_path = ckpt_dir / filename
    save_checkpoint(
        save_path=save_path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        epoch=epoch,
        step=step,
        best_metric=best_metric,
        args=args,
        extra=extra,
    )
    return save_path


# =========================================================
# Optional convenience builder
# =========================================================

def create_optimizer(
    model: torch.nn.Module,
    lr: float,
    weight_decay: float = 0.0,
    optimizer_name: str = "adamw",
    dino_lr_scale: float = 1.0,
) -> torch.optim.Optimizer:
    module = unwrap_model(model)
    params = [p for p in module.parameters() if p.requires_grad]
    dino_lr_scale = float(dino_lr_scale)
    if not math.isfinite(dino_lr_scale) or dino_lr_scale <= 0:
        raise ValueError('dino_lr_scale must be finite and positive.')
    if dino_lr_scale != 1.0:
        backbone = module.image_tokenizer.backbone
        dino_params = [p for p in backbone.parameters() if p.requires_grad]
        dino_ids = {id(p) for p in dino_params}
        task_params = [p for p in params if id(p) not in dino_ids]
        params = []
        if task_params:
            params.append(dict(params=task_params, lr=lr, name='task'))
        if dino_params:
            params.append(dict(params=dino_params, lr=lr * dino_lr_scale, name='dino'))

    name = optimizer_name.lower()
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay)
    raise ValueError(f"Unsupported optimizer_name: {optimizer_name}")


def create_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int = 0,
    min_lr_ratio: float = 0.0,
    warmup_start_ratio: float = 0.0,
) -> WarmupCosineScheduler:
    return WarmupCosineScheduler(
        optimizer=optimizer,
        warmup_steps=warmup_steps,
        total_steps=total_steps,
        min_lr_ratio=min_lr_ratio,
        warmup_start_ratio=warmup_start_ratio,
    )
