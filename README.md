<h1 align="center">π²: A Simple Framework for 2D-to-3D Registration</h1>

<div align="center">

**NeurIPS 2026**

Hao Deng<sup>1</sup>, Xiangtai Yang<sup>1</sup>, Guangmingzi Yang<sup>2</sup>, Xijing Wang<sup>1</sup>,<br>
Yuanxiao Ma<sup>2</sup>, Sisi Li<sup>1</sup>, Zhiqiang Tian<sup>1</sup>, Shaoyi Du<sup>1*</sup>

<sup>1</sup> Xi'an Jiaotong University &nbsp;&nbsp; <sup>2</sup> China Mobile

<a href="https://openreview.net/forum?id=vm3afPOLqE"><img src="https://img.shields.io/badge/Paper-OpenReview-b31b1b" alt="Paper on OpenReview"></a>
<a href="https://arxiv.org/abs/2612.14862"><img src="https://img.shields.io/badge/arXiv-2612.14862-b31b1b" alt="arXiv:2612.14862"></a>
<a href="https://dengh293.github.io/p2i-project-page/"><img src="https://img.shields.io/badge/Project_Page-green" alt="Project Page"></a>

</div>

---

## Overview

π² addresses image-to-point-cloud registration by predicting the coordinates of sampled LiDAR points in the target camera frame. Each prediction retains the identity of its source point, providing paired 3D points for direct, closed-form pose recovery through SVD alignment.

The framework combines image and point-cloud features for camera-coordinate regression. During training, a camera-ray constraint provides complementary geometric supervision.

## Installation

Requires Linux, an NVIDIA GPU, and a CUDA Toolkit (`nvcc`) matching your PyTorch CUDA version (tested on RTX 3090 with Python 3.10, PyTorch 2.4.1+cu124).

```bash
conda create -n p2i python=3.10 -y
conda activate p2i
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m pip install setuptools wheel packaging ninja
python -m pip install spconv-cu120==2.3.6 cumm-cu120==0.4.11
python -m pip install flash-attn==2.7.3 --no-build-isolation
python -m pip install ./third_party/pointops --no-build-isolation
```

Download the pretrained [DINOv2 ViT-S/14 weights (timm format)](https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m) (`vit_small_patch14_dinov2.lvd142m`) for training and place them at `checkpoints/dinov2_vits14.bin` (or set `P2I_DINO_CHECKPOINT_PATH`).

## Data Preparation

Download and extract the paired `.npy` arrays following [CoFiI2P](https://github.com/WHU-USI3DV/CoFiI2P) (or generate them from the official datasets):

| Dataset | Paired `.npy` preprocessing | Original dataset |
| --- | --- | --- |
| KITTI | [CoFiI2P KITTI instructions](https://github.com/WHU-USI3DV/CoFiI2P#kitti-data-preprocessing) | [KITTI Odometry](https://www.cvlibs.net/datasets/kitti/eval_odometry.php) |
| nuScenes | [CoFiI2P nuScenes instructions](https://github.com/WHU-USI3DV/CoFiI2P#nuscenes-data-preprocessing) | [nuScenes](https://www.nuscenes.org/nuscenes#download) |

Organize the extracted files under `data/kitti` and `data/nuscenes` (or point `P2I_KITTI_DATA_PATH` / `P2I_NUSCENES_DATA_PATH` to the directories containing `calib/`+`sequences/` or `train/`+`test/`):

```text
data/kitti/
  calib/00/calib.txt ... calib/10/calib.txt
  sequences/00/ ... sequences/10/
    img_P2/000000.npy, img_P3/000000.npy
    K_P2/000000.npy,   K_P3/000000.npy
    pc_npy_with_normal/000000.npy

data/nuscenes/
  train/{pc,img,int,ext}/<frame>.npy
  test/{pc,img,int,ext}/<frame>.npy
```

- **KITTI**: sequences `00–08` for training and `09–10` for evaluation (`7×N` point clouds with XYZ, intensity, and normals).
- **nuScenes**: default config assumes point clouds are already in the paired camera frame (`dataset.nuscenes_use_identity_extrinsics=true`).

## Training

```bash
# nuScenes (2 GPUs, 16 samples/GPU)
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 \
  main.py --config nuscenes

# KITTI (2 GPUs, 16 samples/GPU)
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 \
  main.py --config kitti
```

Any config field can be overridden via `--options section.key=value` (e.g., `--options train.batch_size=8 train.num_workers=4`). Use `--resume /path/to/checkpoints/last.pth` to resume training.

## Evaluation

Save the nuScenes checkpoint as `checkpoints/p2i_nuscenes.pth`. It includes the DINOv2 image backbone. [Download weights (290 MB)](https://huggingface.co/Dh293/P2I-nuScenes/resolve/main/p2i_nuscenes.pth?download=true) · [Model card](https://huggingface.co/Dh293/P2I-nuScenes)

```bash
# Standalone evaluation (reports RTE, RRE, and Acc under RTE < 2m, RRE < 5°)
CUDA_VISIBLE_DEVICES=0 python evaluate.py --config nuscenes \
  --checkpoint checkpoints/p2i_nuscenes.pth --output runs/eval_nuscenes \
  --seed 3407 --eval_batch_size 4 --num_workers 4
```

## Citation

If you find this work useful in your research, please consider citing:

```bibtex
@inproceedings{deng2026pi2,
  title={$\pi^2$: A Simple Framework for 2D-to-3D Registration},
  author={Deng, Hao and Yang, Xiangtai and Yang, Guangmingzi and Wang, Xijing and Ma, Yuanxiao and Li, Sisi and Tian, Zhiqiang and Du, Shaoyi},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2026}
}
```

## Acknowledgments

This project builds upon [DINOv2](https://github.com/facebookresearch/dinov2), [Pointcept](https://github.com/Pointcept/Pointcept) (`third_party/pointops`, MIT License), [spconv](https://github.com/traveller59/spconv), and [FlashAttention](https://github.com/Dao-AILab/flash-attention).
