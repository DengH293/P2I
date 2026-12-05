from __future__ import annotations

import os
import random
import re
from typing import Any

import numpy as np
import torch
import torch.utils.data as data
from PIL import Image
from torchvision import transforms


DEFAULT_DINO_MODEL_NAME = "vit_small_patch14_dinov2.lvd142m"


def unique_voxel_groups(coords, **kwargs):
    """Same lexicographic grouping as unique(axis=0), with sortable integer keys."""
    # Coordinates are nonnegative after subtracting the point-cloud minimum.
    # Fall back if a packed key would overflow; never hash distinct voxels together.
    if len(coords) == 0 or np.any(coords < 0):
        return np.unique(coords, axis=0, **kwargs)
    sx, sy, sz = (int(v) + 1 for v in coords.max(axis=0))
    if sx * sy * sz > np.iinfo(np.int64).max:
        return np.unique(coords, axis=0, **kwargs)
    keys = (coords[:, 0] * sy + coords[:, 1]) * sz + coords[:, 2]
    return np.unique(keys, **kwargs)


def split_point_cloud_features_np(cloud_np):
    cloud_np = np.asarray(cloud_np, dtype=np.float32)
    if cloud_np.ndim != 2:
        raise ValueError(f"Point cloud must be rank-2, got shape={cloud_np.shape}")

    if cloud_np.shape[0] <= 8 and cloud_np.shape[1] > 8:
        channels, num_points = cloud_np.shape
        if channels < 3:
            raise ValueError(f"Point cloud must have at least 3 channels, got shape={cloud_np.shape}")

        xyz = cloud_np[0:3, :].astype(np.float32)
        intensity = np.zeros((1, num_points), dtype=np.float32)
        normal = np.zeros((3, num_points), dtype=np.float32)

        if channels == 4:
            intensity = cloud_np[3:4, :].astype(np.float32)
        elif channels == 6:
            normal = cloud_np[3:6, :].astype(np.float32)
        elif channels >= 7:
            intensity = cloud_np[3:4, :].astype(np.float32)
            normal = cloud_np[4:7, :].astype(np.float32)
        return xyz, intensity, normal

    if cloud_np.shape[1] < 3:
        raise ValueError(f"Point cloud must have at least 3 columns, got shape={cloud_np.shape}")

    num_points, channels = cloud_np.shape
    xyz = cloud_np[:, 0:3].T.astype(np.float32)
    intensity = np.zeros((1, num_points), dtype=np.float32)
    normal = np.zeros((3, num_points), dtype=np.float32)

    if channels == 4:
        intensity = cloud_np[:, 3:4].T.astype(np.float32)
    elif channels == 6:
        normal = cloud_np[:, 3:6].T.astype(np.float32)
    elif channels >= 7:
        intensity = cloud_np[:, 3:4].T.astype(np.float32)
        normal = cloud_np[:, 4:7].T.astype(np.float32)
    return xyz, intensity, normal


class KittiCalibHelper:
    def __init__(self, root_path):
        self.root_path = root_path
        self.calib_matrix_dict = self.read_calib_files()

    def read_calib_files(self):
        calib_root = os.path.join(self.root_path, "calib")
        seq_folders = [name for name in os.listdir(calib_root)]
        calib_matrix_dict = {}

        for seq in seq_folders:
            calib_file_path = os.path.join(calib_root, seq, "calib.txt")
            with open(calib_file_path, "r") as f:
                for line in f.readlines():
                    seq_int = int(seq)
                    if calib_matrix_dict.get(seq_int) is None:
                        calib_matrix_dict[seq_int] = {}

                    key = line[0:2]
                    mat = np.fromstring(line[4:], sep=" ").reshape((3, 4)).astype(np.float32)

                    if key == "Tr":
                        P = np.identity(4, dtype=np.float32)
                        P[0:3, :] = mat
                        calib_matrix_dict[seq_int][key] = P
                    else:
                        K = mat[0:3, 0:3]
                        calib_matrix_dict[seq_int][key + "_K"] = K

                        fx = K[0, 0]
                        fy = K[1, 1]
                        cx = K[0, 2]
                        cy = K[1, 2]

                        tz = mat[2, 3]
                        tx = (mat[0, 3] - cx * tz) / fx
                        ty = (mat[1, 3] - cy * tz) / fy

                        P = np.identity(4, dtype=np.float32)
                        P[0:3, 3] = np.asarray([tx, ty, tz], dtype=np.float32)
                        calib_matrix_dict[seq_int][key] = P

        return calib_matrix_dict

    def get_matrix(self, seq: int, matrix_key: str):
        return self.calib_matrix_dict[seq][matrix_key]


def build_token_aligned_rays_from_dense_map(ray_map_cam, token_h: int, token_w: int):
    ray_map_cam = np.asarray(ray_map_cam, dtype=np.float32)
    assert ray_map_cam.ndim == 3 and ray_map_cam.shape[0] == 3

    _, H, W = ray_map_cam.shape
    token_h = int(token_h)
    token_w = int(token_w)
    if token_h <= 0 or token_w <= 0:
        raise ValueError(f"token_h/token_w must be positive, got ({token_h}, {token_w})")

    # Match the exact ray downsampling path used by the DINO image tokenizer:
    # bilinear resize on the dense per-pixel ray map, followed by renormalization.
    ray_map_cam_t = torch.from_numpy(ray_map_cam)[None, ...]
    dirs = torch.nn.functional.interpolate(
        ray_map_cam_t,
        size=(token_h, token_w),
        mode="bilinear",
        align_corners=False,
    )[0]
    dirs = dirs.permute(1, 2, 0).reshape(-1, 3).cpu().numpy().astype(np.float32)
    dirs = dirs / np.clip(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-8, None)

    scale_y = float(H) / float(token_h)
    scale_x = float(W) / float(token_w)
    ys = (np.arange(token_h, dtype=np.float32) + 0.5) * scale_y - 0.5
    xs = (np.arange(token_w, dtype=np.float32) + 0.5) * scale_x - 0.5
    grid_y, grid_x = np.meshgrid(ys, xs, indexing="ij")

    origins = np.zeros_like(dirs, dtype=np.float32)
    camera_origin = np.zeros((3,), dtype=np.float32)
    ray_pixels_uv = np.stack(
        [grid_x.reshape(-1).astype(np.float32), grid_y.reshape(-1).astype(np.float32)],
        axis=1,
    )
    return origins, dirs, camera_origin, ray_pixels_uv


def find_ray_target_indices_from_camera_points(
    points_cam: np.ndarray,
    K: np.ndarray,
    img_h: int,
    img_w: int,
    ray_pixels_uv: np.ndarray,
    max_pixel_dist: float = 6.0,
):
    points_cam = np.asarray(points_cam, dtype=np.float32)
    K = np.asarray(K, dtype=np.float32)
    ray_pixels_uv = np.asarray(ray_pixels_uv, dtype=np.float32)

    if points_cam.shape[0] == 0 or ray_pixels_uv.shape[0] == 0:
        return np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.int64)

    z = points_cam[:, 2]
    valid_z = z > 1e-6

    proj = (K @ points_cam.T).T
    uv = proj[:, :2] / np.clip(proj[:, 2:3], 1e-6, None)

    valid_img = (
        (uv[:, 0] >= 0) & (uv[:, 0] < img_w) &
        (uv[:, 1] >= 0) & (uv[:, 1] < img_h)
    )
    valid = valid_z & valid_img

    if not np.any(valid):
        return np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.int64)

    uv_valid = uv[valid]
    valid_indices = np.nonzero(valid)[0].astype(np.int64)

    # Preserve float32 squared distances and first-index tie breaking, without
    # materializing [all_rays, all_visible_points, 2] and its squared copy.
    nearest_local = np.empty(len(ray_pixels_uv), dtype=np.int64)
    nearest_d2 = np.empty(len(ray_pixels_uv), dtype=np.float32)
    for start in range(0, len(ray_pixels_uv), 32):
        stop = min(start + 32, len(ray_pixels_uv))
        du = ray_pixels_uv[start:stop, 0, None] - uv_valid[None, :, 0]
        dv = ray_pixels_uv[start:stop, 1, None] - uv_valid[None, :, 1]
        np.square(du, out=du)
        np.square(dv, out=dv)
        du += dv
        indices = np.argmin(du, axis=1)
        nearest_local[start:stop] = indices
        nearest_d2[start:stop] = du[np.arange(stop - start), indices]

    keep = nearest_d2 <= (max_pixel_dist * max_pixel_dist)
    if not np.any(keep):
        return np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.int64)

    matched_ray_indices = np.nonzero(keep)[0].astype(np.int64)
    matched_point_indices = valid_indices[nearest_local[keep]]

    uniq_points, uniq_pos = np.unique(matched_point_indices, return_index=True)
    matched_point_indices = uniq_points.astype(np.int64)
    matched_ray_indices = matched_ray_indices[uniq_pos].astype(np.int64)
    return matched_point_indices, matched_ray_indices


class BasePCImageDataset(data.Dataset):
    def __init__(self, opt, mode, is_front=False):
        super().__init__()
        for k, v in opt.__dict__.items():
            setattr(self, k, v)

        self.mode = mode
        self.is_front = is_front
        self.dataset_type = str(getattr(self, "dataset_type", "")).strip().lower()

        if not hasattr(self, "pc_scale"):
            self.pc_scale = 1.0
        if not hasattr(self, "point_voxel_size"):
            legacy_model_voxel_size = float(getattr(self, "voxel_size_in", 0.0) or 0.0)
            legacy_dataset_voxel_size = float(getattr(self, "voxel_grid_downsample_size", 0.0) or 0.0)
            if legacy_model_voxel_size > 0.0:
                self.point_voxel_size = legacy_model_voxel_size
            elif legacy_dataset_voxel_size > 0.0 and float(self.pc_scale) > 0.0:
                self.point_voxel_size = legacy_dataset_voxel_size / float(self.pc_scale)
            else:
                self.point_voxel_size = 0.1 / max(float(self.pc_scale), 1.0)
        self.point_voxel_size = float(self.point_voxel_size)
        self.voxel_size_in = self.point_voxel_size
        self.voxel_grid_downsample_size = self.point_voxel_size * float(self.pc_scale)
        if not hasattr(self, "img_input_mode"):
            self.img_input_mode = "rgb_ray"
        if not hasattr(self, "point_aug_transform_mode"):
            self.point_aug_transform_mode = "center"
        self.point_aug_transform_mode = str(self.point_aug_transform_mode).strip().lower()
        if self.point_aug_transform_mode not in {"center", "camera_origin"}:
            raise ValueError(
                "point_aug_transform_mode must be one of {'center', 'camera_origin'}, "
                f"got {self.point_aug_transform_mode!r}"
            )
        if not hasattr(self, "camera_origin_input_frame"):
            self.camera_origin_input_frame = "camera"
        self.camera_origin_input_frame = str(self.camera_origin_input_frame).strip().lower()
        if self.camera_origin_input_frame not in {"camera", "pc"}:
            raise ValueError(
                "camera_origin_input_frame must be one of {'camera', 'pc'}, "
                f"got {self.camera_origin_input_frame!r}"
            )
        if not hasattr(self, "dino_model_name"):
            self.dino_model_name = DEFAULT_DINO_MODEL_NAME

        self.output_img_H, self.output_img_W = self.resolve_output_image_size()
        self.dataset = []


    def resolve_dino_model_name(self) -> str:
        return str(getattr(self, "dino_model_name", DEFAULT_DINO_MODEL_NAME)).strip() or DEFAULT_DINO_MODEL_NAME

    def resolve_dino_patch_size(self) -> int:
        match = re.search(r"patch(\d+)", self.resolve_dino_model_name().lower())
        return int(match.group(1)) if match else 14

    def resolve_output_image_size(self) -> tuple[int, int]:
        target_h = int(getattr(self, "img_H", 0))
        target_w = int(getattr(self, "img_W", 0))
        if target_h <= 0 or target_w <= 0:
            raise ValueError(f"img_H/img_W must be positive, got ({target_h}, {target_w})")


        patch = self.resolve_dino_patch_size()
        aligned_h = (target_h // patch) * patch
        aligned_w = (target_w // patch) * patch
        if aligned_h < patch or aligned_w < patch:
            raise ValueError(
                f"DINO requires crop sizes >= patch size {patch}, got target ({target_h}, {target_w})"
            )
        return aligned_h, aligned_w


    def build_ray_supervision_grid(
        self,
        ray_map_cam: np.ndarray,
        img_h: int,
        img_w: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        ray_map_cam = np.asarray(ray_map_cam, dtype=np.float32)
        img_h = int(img_h)
        img_w = int(img_w)

        patch = self.resolve_dino_patch_size()
        if img_h % patch != 0 or img_w % patch != 0:
            raise ValueError(
                f"DINO ray supervision expects image size divisible by patch={patch}, "
                f"got ({img_h}, {img_w})"
            )
        token_h = img_h // patch
        token_w = img_w // patch
        ray_origins, ray_dirs, camera_origin, ray_pixels_uv = build_token_aligned_rays_from_dense_map(
            ray_map_cam,
            token_h=token_h,
            token_w=token_w,
        )
        max_pixel_dist = 0.5 * float(np.hypot(float(img_h) / float(token_h), float(img_w) / float(token_w)))
        return ray_origins, ray_dirs, camera_origin, ray_pixels_uv, max_pixel_dist


    def resolve_point_voxel_size(self) -> float:
        point_voxel_size = float(getattr(self, "point_voxel_size", 0.0) or 0.0)
        if point_voxel_size > 0.0:
            return point_voxel_size

        voxel_size_in = float(getattr(self, "voxel_size_in", 0.0) or 0.0)
        if voxel_size_in > 0.0:
            return voxel_size_in

        physical_voxel_size = float(getattr(self, "voxel_grid_downsample_size", 0.0) or 0.0)
        pc_scale = float(getattr(self, "pc_scale", 0.0) or 0.0)
        if physical_voxel_size > 0.0 and pc_scale > 0.0:
            return physical_voxel_size / pc_scale

        raise ValueError(
            "Unable to resolve point voxel size. "
            "Expected point_voxel_size or legacy voxel_size_in / voxel_grid_downsample_size."
        )


    def log_dataset_ready(self):
        print(f"{self.mode} set: {len(self.dataset)} frames")
        print(f"load {self.mode} data complete")
        print(f"dataset_type = {self.dataset_type}")
        print(f"img_input_mode = {self.img_input_mode}")
        print(f"point_aug_transform_mode = {self.point_aug_transform_mode}")
        print(f"camera_origin_input_frame = {self.camera_origin_input_frame}")
        print(f"output_img_size = ({self.output_img_H}, {self.output_img_W})")
        print(f"point_voxel_size = {self.point_voxel_size}")

    def seed_index(self, index: int):
        if self.mode == "train":
            return
        (seed,) = np.random.SeedSequence([index]).generate_state(1)
        seed = int(seed)
        np.random.seed(seed)
        random.seed(seed)

    def __len__(self):
        return len(self.dataset)


    def prepare_generic_image(self, img, K):
        scale = max(
            float(self.output_img_W) / float(img.shape[1]),
            float(self.output_img_H) / float(img.shape[0]),
            1.0,
        )
        if abs(scale - 1.0) > 1e-6:
            new_w = int(round(img.shape[1] * scale))
            new_h = int(round(img.shape[0] * scale))
            img = np.array(Image.fromarray(img).resize((new_w, new_h), resample=Image.BILINEAR))
            K = self.camera_matrix_scaling(K, scale)
        return img, K

    def sample_crop_offsets(self, img_h, img_w, target_h=None, target_w=None):
        target_h = int(self.output_img_H if target_h is None else target_h)
        target_w = int(self.output_img_W if target_w is None else target_w)
        if target_w > img_w or target_h > img_h:
            raise RuntimeError(
                f"Crop size ({target_w}, {target_h}) is larger than image ({img_w}, {img_h})."
            )

        if self.mode == "train":
            img_crop_dx = random.randint(0, img_w - target_w)
            img_crop_dy = random.randint(0, img_h - target_h)
        else:
            img_crop_dx = int((img_w - target_w) / 2)
            img_crop_dy = int((img_h - target_h) / 2)
        return img_crop_dx, img_crop_dy

    def crop_image_and_update_intrinsics(self, img, K):
        crop_dx, crop_dy = self.sample_crop_offsets(img.shape[0], img.shape[1])
        target_h = self.output_img_H
        target_w = self.output_img_W

        img = img[crop_dy: crop_dy + target_h, crop_dx: crop_dx + target_w, :]

        K = self.camera_matrix_cropping(K, dx=crop_dx, dy=crop_dy)
        return img, K


    def select_point_indices_by_voxel(self, pointcloud, voxel_size, mode="random"):
        pointcloud = np.asarray(pointcloud, dtype=np.float32)
        if pointcloud.ndim != 2 or pointcloud.shape[0] != 3:
            raise ValueError(f"Point cloud must be [3, N], got shape={pointcloud.shape}")

        if pointcloud.shape[1] == 0:
            return np.zeros((0,), dtype=np.int64)

        voxel_size = float(voxel_size)
        if voxel_size <= 0:
            raise ValueError(f"voxel_size must be > 0, got {voxel_size}")

        if mode not in ["random", "center"]:
            raise ValueError(f"Unsupported mode: {mode}")

        pts = pointcloud.T
        coord_min = pts.min(axis=0, keepdims=True)
        voxel_coords = np.floor((pts - coord_min) / voxel_size).astype(np.int64)

        if mode == "random":
            perm = np.random.permutation(pts.shape[0])
            voxel_coords_perm = voxel_coords[perm]
            _, selected_indices = unique_voxel_groups(voxel_coords_perm, return_index=True)
            selected_indices = perm[selected_indices]
            selected_indices.sort()
            return selected_indices.astype(np.int64)

        _, inverse, counts = unique_voxel_groups(voxel_coords, return_inverse=True, return_counts=True)
        num_voxels = counts.shape[0]

        sums = np.zeros((num_voxels, 3), dtype=np.float32)
        np.add.at(sums, inverse, pts)
        centers = sums / counts[:, None].astype(np.float32)

        diff = pts - centers[inverse]
        dist2 = np.sum(diff * diff, axis=1)

        order = np.lexsort((dist2, inverse))
        inverse_sorted = inverse[order]

        keep = np.empty(order.shape[0], dtype=bool)
        keep[0] = True
        keep[1:] = inverse_sorted[1:] != inverse_sorted[:-1]

        selected_indices = order[keep]
        selected_indices.sort()
        return selected_indices.astype(np.int64)


    def camera_matrix_cropping(self, K: np.ndarray, dx: float, dy: float):
        K_crop = np.copy(K)
        K_crop[0, 2] -= dx
        K_crop[1, 2] -= dy
        return K_crop

    def camera_matrix_scaling(self, K: np.ndarray, s: float):
        K_scale = np.copy(K)
        K_scale[0, 0] *= s
        K_scale[1, 1] *= s
        K_scale[0, 2] *= s
        K_scale[1, 2] *= s
        K_scale[2, 2] = 1.0
        return K_scale


    def augment_img(self, img_np):
        brightness = (0.8, 1.2)
        contrast = (0.8, 1.2)
        saturation = (0.8, 1.2)
        hue = (-0.1, 0.1)
        color_aug = transforms.ColorJitter(brightness, contrast, saturation, hue)
        return np.array(color_aug(Image.fromarray(img_np)))

    def angles2rotation_matrix(self, angles):
        rx = np.array(
            [
                [1, 0, 0],
                [0, np.cos(angles[0]), -np.sin(angles[0])],
                [0, np.sin(angles[0]), np.cos(angles[0])],
            ],
            dtype=np.float32,
        )
        ry = np.array(
            [
                [np.cos(angles[1]), 0, np.sin(angles[1])],
                [0, 1, 0],
                [-np.sin(angles[1]), 0, np.cos(angles[1])],
            ],
            dtype=np.float32,
        )
        rz = np.array(
            [
                [np.cos(angles[2]), -np.sin(angles[2]), 0],
                [np.sin(angles[2]), np.cos(angles[2]), 0],
                [0, 0, 1],
            ],
            dtype=np.float32,
        )
        return np.dot(rz, np.dot(ry, rx)).astype(np.float32)

    def generate_random_transform(
        self,
        P_tx_amplitude,
        P_ty_amplitude,
        P_tz_amplitude,
        P_Rx_amplitude,
        P_Ry_amplitude,
        P_Rz_amplitude,
    ):
        t = [
            random.uniform(-P_tx_amplitude, P_tx_amplitude),
            random.uniform(-P_ty_amplitude, P_ty_amplitude),
            random.uniform(-P_tz_amplitude, P_tz_amplitude),
        ]
        angles = [
            random.uniform(-P_Rx_amplitude, P_Rx_amplitude),
            random.uniform(-P_Ry_amplitude, P_Ry_amplitude),
            random.uniform(-P_Rz_amplitude, P_Rz_amplitude),
        ]

        rotation_mat = self.angles2rotation_matrix(angles)
        P_random = np.identity(4, dtype=np.float32)
        P_random[0:3, 0:3] = rotation_mat
        P_random[0:3, 3] = np.asarray(t, dtype=np.float32)
        return P_random

    def build_input_transform_from_aug(
        self,
        *,
        T_cam_from_pc: np.ndarray,
        pc_center: np.ndarray,
        P_random: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        mode = self.point_aug_transform_mode
        R_aug = P_random[0:3, 0:3].astype(np.float32)
        t_aug = P_random[0:3, 3].astype(np.float32)

        if mode == "center":
            center = pc_center[:, 0].astype(np.float32)
            T_input_from_pc = np.eye(4, dtype=np.float32)
            T_input_from_pc[0:3, 0:3] = R_aug
            T_input_from_pc[0:3, 3] = center + t_aug - (R_aug @ center)
            T_pc_from_input = np.linalg.inv(T_input_from_pc).astype(np.float32)
            T_cam_from_input = (T_cam_from_pc @ T_pc_from_input).astype(np.float32)
            return T_input_from_pc, T_cam_from_input

        if mode == "camera_origin":
            # CorrI2P-style augmentation: map points into camera coordinates first,
            # then apply the sampled perturbation around the camera origin.
            T_input_from_pc = (P_random @ T_cam_from_pc).astype(np.float32)
            T_cam_from_input = np.linalg.inv(P_random).astype(np.float32)
            return T_input_from_pc, T_cam_from_input

        raise ValueError(f"Unsupported point_aug_transform_mode: {mode}")


    def resolve_input_norm_to_phys_rot(self, T_cam_from_pc: np.ndarray) -> np.ndarray:
        if self.point_aug_transform_mode == "camera_origin" and self.camera_origin_input_frame == "pc":
            T_cam_from_pc = np.asarray(T_cam_from_pc, dtype=np.float32)
            if T_cam_from_pc.shape != (4, 4):
                raise ValueError(f"T_cam_from_pc must be [4, 4], got shape={T_cam_from_pc.shape}")
            return T_cam_from_pc[0:3, 0:3].astype(np.float32)
        return np.eye(3, dtype=np.float32)

    def maybe_reexpress_camera_origin_input_frame(
        self,
        *,
        pc_input_norm: np.ndarray,
        sn_input: np.ndarray,
        T_cam_from_pc: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pc_input_norm = np.asarray(pc_input_norm, dtype=np.float32)
        sn_input = np.asarray(sn_input, dtype=np.float32)
        input_norm_to_phys_rot = self.resolve_input_norm_to_phys_rot(T_cam_from_pc)

        if self.point_aug_transform_mode != "camera_origin" or self.camera_origin_input_frame != "pc":
            return pc_input_norm.astype(np.float32), sn_input.astype(np.float32), input_norm_to_phys_rot

        phys_to_norm_rot = input_norm_to_phys_rot.transpose().astype(np.float32)
        pc_input_norm = np.dot(phys_to_norm_rot, pc_input_norm).astype(np.float32)
        sn_input = np.dot(phys_to_norm_rot, sn_input).astype(np.float32)
        return pc_input_norm, sn_input, input_norm_to_phys_rot

    def build_point_position_encoding_input(
        self,
        *,
        pc_input_norm: np.ndarray,
        pc_center_input_raw: np.ndarray,
        pc_scale: float,
        pc_input_norm_to_phys_rot: np.ndarray | None = None,
    ) -> np.ndarray:
        pc_input_norm = np.asarray(pc_input_norm, dtype=np.float32)
        pc_center_input_raw = np.asarray(pc_center_input_raw, dtype=np.float32)
        pc_scale = float(pc_scale)
        if pc_input_norm_to_phys_rot is None:
            pc_input_norm_to_phys_rot = np.eye(3, dtype=np.float32)
        pc_input_norm_to_phys_rot = np.asarray(pc_input_norm_to_phys_rot, dtype=np.float32)

        if pc_input_norm.ndim != 2 or pc_input_norm.shape[0] != 3:
            raise ValueError(f"pc_input_norm must be [3,N], got shape={pc_input_norm.shape}")
        if pc_center_input_raw.shape != (3, 1):
            raise ValueError(
                f"pc_center_input_raw must be [3,1], got shape={pc_center_input_raw.shape}"
            )
        if pc_input_norm_to_phys_rot.shape != (3, 3):
            raise ValueError(
                "pc_input_norm_to_phys_rot must be [3,3], got "
                f"shape={pc_input_norm_to_phys_rot.shape}"
            )
        if pc_scale <= 0.0:
            raise ValueError(f"pc_scale must be positive, got {pc_scale}")

        phys_to_norm_rot = pc_input_norm_to_phys_rot.transpose().astype(np.float32)
        center_scaled_phys = (pc_center_input_raw / pc_scale).astype(np.float32)
        center_in_model = np.dot(phys_to_norm_rot, center_scaled_phys).astype(np.float32)
        pc_input_abs = (pc_input_norm + center_in_model).astype(np.float32)
        return np.concatenate([pc_input_norm, pc_input_abs], axis=0).astype(np.float32)

    def build_dense_ray_map(self, K: np.ndarray, H: int, W: int) -> np.ndarray:
        ys, xs = np.meshgrid(
            np.arange(H, dtype=np.float32),
            np.arange(W, dtype=np.float32),
            indexing="ij",
        )
        ones = np.ones_like(xs, dtype=np.float32)
        pix = np.stack([xs, ys, ones], axis=-1).reshape(-1, 3)
        K_inv = np.linalg.inv(K).astype(np.float32)

        rays = (K_inv @ pix.T).T
        rays = rays / np.clip(np.linalg.norm(rays, axis=1, keepdims=True), 1e-8, None)
        rays = rays.reshape(H, W, 3).transpose(2, 0, 1).astype(np.float32)
        return rays

    def make_image_input(self, img_rgb: torch.Tensor, ray_map_cam: torch.Tensor) -> torch.Tensor:
        mode = self.img_input_mode.lower()
        if mode == "rgb":
            return img_rgb
        if mode == "rgb_ray":
            return torch.cat([img_rgb, ray_map_cam], dim=0)
        raise ValueError(f"Unsupported img_input_mode: {self.img_input_mode}")
