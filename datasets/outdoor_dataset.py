from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from PIL import Image

from .base import BasePCImageDataset


@dataclass
class OutdoorRawFrame:
    img: np.ndarray
    pc_raw: np.ndarray
    intensity: np.ndarray
    sn_raw: np.ndarray
    K: np.ndarray
    T_cam_from_pc: np.ndarray
    sample_meta: dict[str, Any] | None = None


class OutdoorDataSource:
    dataset_type = "outdoor"

    def __len__(self):
        raise NotImplementedError

    def get_raw_frame(self, index: int) -> OutdoorRawFrame:
        raise NotImplementedError


class OutdoorPCImageDataset(BasePCImageDataset):
    def __init__(self, opt, mode, data_source: OutdoorDataSource, is_front=False):
        super().__init__(opt, mode, is_front=is_front)
        self.intensity_divisor = float(getattr(opt, 'intensity_divisor', 1.0))
        if not np.isfinite(self.intensity_divisor) or self.intensity_divisor <= 0.0:
            raise ValueError('intensity_divisor must be finite and positive.')
        self.point_in_channels = getattr(opt, 'point_in_channels', 7)
        if self.point_in_channels not in (4, 7):
            raise ValueError('point_in_channels must be 4 or 7.')
        self.data_source = data_source
        self.dataset = data_source
        prefix = 'train' if self.mode == 'train' else 'val'
        self.point_limit = int(getattr(opt, f'{prefix}_point_limit', 0) or 0)
        if self.point_limit < 0:
            raise ValueError(f'{prefix}_point_limit must be nonnegative.')
        self.log_dataset_ready()

    def __getitem__(self, index):
        self.seed_index(index)
        raw_frame = self.data_source.get_raw_frame(index)
        return self.build_sample_from_raw_frame(index, raw_frame)

    def sample_point_augmentation_transform(self) -> np.ndarray:
        prefix = "train" if self.mode == "train" else "val"
        return self.generate_random_transform(
            getattr(self, f"{prefix}_P_tx_amplitude"),
            getattr(self, f"{prefix}_P_ty_amplitude"),
            getattr(self, f"{prefix}_P_tz_amplitude"),
            getattr(self, f"{prefix}_P_Rx_amplitude"),
            getattr(self, f"{prefix}_P_Ry_amplitude"),
            getattr(self, f"{prefix}_P_Rz_amplitude"),
        )

    def build_augmented_point_cloud_inputs(
        self,
        *,
        pc_raw: np.ndarray,
        pc_center_raw: np.ndarray,
        pc_gt_cam_raw: np.ndarray,
        sn_raw: np.ndarray,
        T_cam_from_pc: np.ndarray,
        P_random: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        sn_unit = sn_raw.copy()
        sn_norm = np.linalg.norm(sn_unit, axis=0, keepdims=True)
        sn_unit = (sn_unit / np.clip(sn_norm, 1e-8, None)).astype(np.float32)

        if self.point_aug_transform_mode == "camera_origin":
            # CorrI2P-style augmentation is easiest to reason about directly in
            # camera coordinates: first build the GT camera-frame cloud, then
            # perturb it with the sampled extrinsic error.
            R_aug = P_random[0:3, 0:3].astype(np.float32)
            t_aug = P_random[0:3, 3:4].astype(np.float32)
            R_cam_from_pc = T_cam_from_pc[0:3, 0:3].astype(np.float32)

            pc_input_raw = (np.dot(R_aug, pc_gt_cam_raw) + t_aug).astype(np.float32)
            sn_cam = np.dot(R_cam_from_pc, sn_unit).astype(np.float32)
            sn_input = np.dot(R_aug, sn_cam).astype(np.float32)
            T_cam_from_input = np.linalg.inv(P_random).astype(np.float32)
            R_input = np.dot(R_aug, R_cam_from_pc).astype(np.float32)
            return pc_input_raw, sn_input, T_cam_from_input, R_input

        T_input_from_pc, T_cam_from_input = self.build_input_transform_from_aug(
            T_cam_from_pc=T_cam_from_pc,
            pc_center=pc_center_raw,
            P_random=P_random,
        )
        R_input = T_input_from_pc[0:3, 0:3].astype(np.float32)
        t_input = T_input_from_pc[0:3, 3:4].astype(np.float32)
        pc_input_raw = (np.dot(R_input, pc_raw) + t_input).astype(np.float32)
        sn_input = np.dot(R_input, sn_unit).astype(np.float32)
        return pc_input_raw, sn_input, T_cam_from_input, R_input

    def build_sample_from_raw_frame(self, index: int, raw_frame: OutdoorRawFrame):
        img = np.asarray(raw_frame.img)
        if img.ndim != 3 or img.shape[2] != 3:
            raise ValueError(f"Image must be HxWx3, got shape={img.shape}")
        if img.dtype != np.uint8:
            if img.max() <= 1.0:
                img = np.clip(img * 255.0, 0.0, 255.0).astype(np.uint8)
            else:
                img = np.clip(img, 0.0, 255.0).astype(np.uint8)

        pc_raw = np.asarray(raw_frame.pc_raw, dtype=np.float32)
        intensity = np.asarray(raw_frame.intensity, dtype=np.float32)
        sn_raw = np.asarray(raw_frame.sn_raw, dtype=np.float32)
        K = np.asarray(raw_frame.K, dtype=np.float32)
        T_cam_from_pc = np.asarray(raw_frame.T_cam_from_pc, dtype=np.float32)

        if pc_raw.ndim != 2 or pc_raw.shape[0] != 3:
            raise ValueError(f"pc_raw must be [3, N], got shape={pc_raw.shape}")
        if intensity.shape != (1, pc_raw.shape[1]):
            raise ValueError(
                f"intensity must be [1, N] and align with pc_raw, got {intensity.shape} vs {pc_raw.shape}"
            )
        if sn_raw.shape != (3, pc_raw.shape[1]):
            raise ValueError(
                f"sn_raw must be [3, N] and align with pc_raw, got {sn_raw.shape} vs {pc_raw.shape}"
            )
        if pc_raw.shape[1] == 0:
            raise RuntimeError(f"Empty point cloud at dataset index={index}")

        # Select without replacement before voxelization; keep all channels aligned.
        if self.point_limit and pc_raw.shape[1] > self.point_limit:
            selected = np.random.permutation(pc_raw.shape[1])[:self.point_limit]
            pc_raw = pc_raw[:, selected]
            intensity = intensity[:, selected]
            sn_raw = sn_raw[:, selected]

        pc_scale = float(self.pc_scale)
        pc_scaled_for_select = (pc_raw / pc_scale).astype(np.float32)
        selected_indices = self.select_point_indices_by_voxel(
            pc_scaled_for_select,
            voxel_size=self.resolve_point_voxel_size(),
            mode="center",
        )
        if selected_indices.shape[0] == 0:
            raise RuntimeError(f"Empty point cloud after normalized downsampling at dataset index={index}")

        pc_raw = pc_raw[:, selected_indices].astype(np.float32)
        intensity = intensity[:, selected_indices].astype(np.float32)
        sn_raw = sn_raw[:, selected_indices].astype(np.float32)

        pc_gt_cam_raw = (
            np.dot(T_cam_from_pc[0:3, 0:3], pc_raw) + T_cam_from_pc[0:3, 3:4]
        ).astype(np.float32)
        pc_center_raw = np.mean(pc_raw, axis=1, keepdims=True).astype(np.float32)
        pc_gt_cam = (pc_gt_cam_raw / pc_scale).astype(np.float32)

        P_random = self.sample_point_augmentation_transform()
        pc_input_raw, sn_input, T_cam_from_input, R_input = self.build_augmented_point_cloud_inputs(
            pc_raw=pc_raw,
            pc_center_raw=pc_center_raw,
            pc_gt_cam_raw=pc_gt_cam_raw,
            sn_raw=sn_raw,
            T_cam_from_pc=T_cam_from_pc,
            P_random=P_random,
        )
        pc_center_input = np.mean(pc_input_raw, axis=1, keepdims=True).astype(np.float32)
        pc_input = ((pc_input_raw - pc_center_input) / pc_scale).astype(np.float32)
        pc_input, sn_input, pc_input_norm_to_phys_rot = self.maybe_reexpress_camera_origin_input_frame(
            pc_input_norm=pc_input,
            sn_input=sn_input,
            T_cam_from_pc=T_cam_from_pc,
        )

        pc_vis_cam = (
            np.dot(T_cam_from_input[0:3, 0:3], pc_input_raw) + T_cam_from_input[0:3, 3:4]
        ).astype(np.float32)

        pc_points_input_norm = torch.from_numpy(pc_input.T.astype(np.float32))
        pc_points_input_pos = torch.from_numpy(
            self.build_point_position_encoding_input(
                pc_input_norm=pc_input,
                pc_center_input_raw=pc_center_input,
                pc_scale=pc_scale,
                pc_input_norm_to_phys_rot=pc_input_norm_to_phys_rot,
            ).T.astype(np.float32)
        )
        pc_points_input_phys = torch.from_numpy(pc_input_raw.T.astype(np.float32))
        pc_points_gt_cam = torch.from_numpy(pc_gt_cam.T.astype(np.float32))
        pc_points_gt_cam_raw = torch.from_numpy(pc_gt_cam_raw.T.astype(np.float32))
        pc_points_vis_cam = torch.from_numpy(pc_vis_cam.T.astype(np.float32))

        # Normalize intensity at model input (a divisor of 1 leaves values unchanged).
        if self.intensity_divisor != 1.0:
            intensity = np.clip(intensity / self.intensity_divisor, 0.0, 1.0)
        point_features = [pc_input, intensity]
        if self.point_in_channels == 7:
            point_features.append(sn_input)
        pc_feats = torch.from_numpy(
            np.concatenate(point_features, axis=0).T.astype(np.float32)
        )

        new_w = int(round(img.shape[1] * 0.5))
        new_h = int(round(img.shape[0] * 0.5))
        img = np.array(Image.fromarray(img).resize((new_w, new_h), resample=Image.BILINEAR))
        K = self.camera_matrix_scaling(K, 0.5)
        img, K = self.prepare_generic_image(img, K)
        img, K = self.crop_image_and_update_intrinsics(img, K)
        K_full = np.copy(K)

        if self.mode == "train":
            img = self.augment_img(img)

        out_h, out_w = int(img.shape[0]), int(img.shape[1])
        img_rgb = torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1).contiguous()
        ray_map_cam_np = self.build_dense_ray_map(K_full, out_h, out_w)
        ray_map_cam = torch.from_numpy(ray_map_cam_np.astype(np.float32))
        img_input = self.make_image_input(img_rgb, ray_map_cam)


        sample: dict[str, Any] = {
            "img": img_rgb,
            "img_input": img_input,
            "ray_map_cam": ray_map_cam,
            "pc_points_input_norm": pc_points_input_norm,
            "pc_points_input_pos": pc_points_input_pos,
            "pc_feats": pc_feats,
            "pc_points_gt_cam": pc_points_gt_cam,
            "pc_points_gt_cam_raw": pc_points_gt_cam_raw,
            "pc_points_input_phys": pc_points_input_phys,
            "pc_points_vis_cam": pc_points_vis_cam,
            "pc_center": torch.from_numpy(pc_center_input[:, 0].astype(np.float32)),
            "pc_scale": torch.tensor([pc_scale], dtype=torch.float32),
            "pc_input_norm_to_phys_rot": torch.from_numpy(pc_input_norm_to_phys_rot.astype(np.float32)),
            "R_aug": torch.from_numpy(R_input.astype(np.float32)),
            "T_cam_from_pc": torch.from_numpy(T_cam_from_pc.astype(np.float32)),
            "T_cam_from_input": torch.from_numpy(T_cam_from_input.astype(np.float32)),
            "pc_data_dict": {
                "points": pc_points_input_norm,
                "feats": pc_feats,
            },
            "K_full": torch.from_numpy(K_full.astype(np.float32)),
            "index": index,
        }

        if raw_frame.sample_meta is not None:
            sample["meta"] = raw_frame.sample_meta
        return sample
