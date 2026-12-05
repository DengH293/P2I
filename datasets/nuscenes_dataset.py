from __future__ import annotations

import os

import numpy as np

from .base import split_point_cloud_features_np
from .outdoor_dataset import OutdoorDataSource, OutdoorPCImageDataset, OutdoorRawFrame


class NuScenesOutdoorDataSource(OutdoorDataSource):
    dataset_type = "nuscenes"

    def __init__(self, root_path, mode, use_identity_extrinsics: bool = False):
        self.root_path = root_path
        self.mode = str(mode).strip().lower()
        self.use_identity_extrinsics = bool(use_identity_extrinsics)
        self.records = self.make_records(root_path, self.mode)

    def __len__(self):
        return len(self.records)

    def resolve_split_dir(self, root_path, mode):
        if mode == "train":
            candidates = ["train"]
        elif mode in {"val", "test"}:
            candidates = ["val", "test"]
        else:
            raise ValueError(f"Invalid mode for nuscenes: {mode}")

        for name in candidates:
            split_dir = os.path.join(root_path, name)
            if os.path.isdir(split_dir):
                return split_dir, name
        raise FileNotFoundError(
            f"Could not find nuScenes split directory for mode={mode}. Tried {candidates} under {root_path}"
        )

    def make_records(self, root_path, mode):
        split_dir, split_name = self.resolve_split_dir(root_path, mode)
        pc_dir = os.path.join(split_dir, "pc")
        img_dir = os.path.join(split_dir, "img")
        int_dir = os.path.join(split_dir, "int")
        ext_dir = os.path.join(split_dir, "ext")

        required_dirs = [pc_dir, img_dir, int_dir]
        if not self.use_identity_extrinsics:
            required_dirs.append(ext_dir)
        for required_dir in required_dirs:
            if not os.path.isdir(required_dir):
                raise FileNotFoundError(f"nuScenes directory does not exist: {required_dir}")

        filenames = sorted(name for name in os.listdir(pc_dir) if name.endswith(".npy"))
        if len(filenames) == 0:
            raise RuntimeError(f"No .npy files found in nuScenes point cloud dir: {pc_dir}")

        records = []
        for filename in filenames:
            records.append(
                {
                    "split_name": split_name,
                    "filename": filename,
                    "img_path": os.path.join(img_dir, filename),
                    "pc_path": os.path.join(pc_dir, filename),
                    "int_path": os.path.join(int_dir, filename),
                    "ext_path": os.path.join(ext_dir, filename) if os.path.isdir(ext_dir) else None,
                }
            )
        return records

    @staticmethod
    def load_extrinsic_matrix(path: str) -> np.ndarray:
        matrix = np.asarray(np.load(path), dtype=np.float32)
        if matrix.shape == (3, 4):
            homo = np.eye(4, dtype=np.float32)
            homo[:3, :] = matrix
            return homo
        if matrix.shape != (4, 4):
            raise ValueError(f"Expected nuScenes ext matrix shape (4,4) or (3,4), got {matrix.shape} at {path}")
        return matrix

    def get_raw_frame(self, index: int) -> OutdoorRawFrame:
        metadata = self.records[index]
        img_path = metadata["img_path"]
        pc_path = metadata["pc_path"]
        int_path = metadata["int_path"]
        ext_path = metadata["ext_path"]

        required_files = [img_path, pc_path, int_path]
        if not self.use_identity_extrinsics:
            required_files.append(ext_path)
        for path in required_files:
            if not os.path.isfile(path):
                raise FileNotFoundError(f"nuScenes file does not exist: {path}")

        img = np.load(img_path)
        K = np.load(int_path).astype(np.float32)
        if self.use_identity_extrinsics:
            T_cam_from_pc = np.eye(4, dtype=np.float32)
        else:
            T_cam_from_pc = self.load_extrinsic_matrix(ext_path)
        cloud_np = np.load(pc_path).astype(np.float32)
        pc_raw, intensity, sn_raw = split_point_cloud_features_np(cloud_np)

        return OutdoorRawFrame(
            img=img,
            pc_raw=pc_raw,
            intensity=intensity,
            sn_raw=sn_raw,
            K=K,
            T_cam_from_pc=T_cam_from_pc,
            sample_meta={
                "split_name": metadata["split_name"],
                "filename": metadata["filename"],
                "img_path": img_path,
                "pc_path": pc_path,
                "int_path": int_path,
                "ext_path": ext_path,
                "uses_identity_extrinsics": bool(self.use_identity_extrinsics),
            },
        )


class NuScenesPCImageDataset(OutdoorPCImageDataset):
    def __init__(self, opt, mode, is_front=False):
        opt.dataset_type = "nuscenes"
        data_source = NuScenesOutdoorDataSource(
            os.path.expanduser(opt.data_path),
            mode,
            use_identity_extrinsics=bool(getattr(opt, "nuscenes_use_identity_extrinsics", False)),
        )
        super().__init__(opt, mode, data_source=data_source, is_front=is_front)
