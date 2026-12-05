from __future__ import annotations

import os

import numpy as np

from .base import KittiCalibHelper
from .outdoor_dataset import OutdoorDataSource, OutdoorPCImageDataset, OutdoorRawFrame


class KittiOutdoorDataSource(OutdoorDataSource):
    dataset_type = "kitti"

    def __init__(self, root_path, mode):
        self.root_path = root_path
        self.mode = mode
        self.records = self.make_records(root_path, mode)
        self.calibhelper = KittiCalibHelper(root_path)

    def __len__(self):
        return len(self.records)

    def make_records(self, root_path, mode):
        records = []

        if mode == "train":
            seq_list = list(range(9))
        elif mode == "val":
            seq_list = [9, 10]
        else:
            raise ValueError("Invalid mode. Only 'train' or 'val' are supported.")

        for seq in seq_list:
            img2_folder = os.path.join(root_path, "sequences", f"{seq:02d}", "img_P2")
            img3_folder = os.path.join(root_path, "sequences", f"{seq:02d}", "img_P3")
            pc_folder = os.path.join(root_path, "sequences", f"{seq:02d}", "pc_npy_with_normal")
            K2_folder = os.path.join(root_path, "sequences", f"{seq:02d}", "K_P2")
            K3_folder = os.path.join(root_path, "sequences", f"{seq:02d}", "K_P3")

            filenames = sorted(name for name in os.listdir(img2_folder) if name.endswith('.npy'))
            if not filenames:
                raise ValueError(f'No KITTI frames in {img2_folder}')
            for filename in filenames:
                frame_index = int(filename[:-4])
                if filename != f'{frame_index:06d}.npy':
                    raise ValueError(f'Expected a six-digit KITTI frame filename: {filename}')
                records.append((img2_folder, pc_folder, K2_folder, seq, frame_index, "P2"))
                records.append((img3_folder, pc_folder, K3_folder, seq, frame_index, "P3"))
        return records

    def get_raw_frame(self, index: int) -> OutdoorRawFrame:
        img_folder, pc_folder, K_folder, seq, frame_index, camera_key = self.records[index]

        img = np.load(os.path.join(img_folder, f"{frame_index:06d}.npy"))
        data = np.load(os.path.join(pc_folder, f"{frame_index:06d}.npy"))
        K = np.load(os.path.join(K_folder, f"{frame_index:06d}.npy")).astype(np.float32)

        pc_raw = data[0:3, :].astype(np.float32)
        intensity = data[3:4, :].astype(np.float32)
        sn_raw = data[4:, :].astype(np.float32)

        T_cam_from_pc = np.dot(
            self.calibhelper.get_matrix(seq, camera_key),
            self.calibhelper.get_matrix(seq, "Tr"),
        ).astype(np.float32)

        return OutdoorRawFrame(
            img=img,
            pc_raw=pc_raw,
            intensity=intensity,
            sn_raw=sn_raw,
            K=K,
            T_cam_from_pc=T_cam_from_pc,
            sample_meta={
                "seq": int(seq),
                "frame_index": int(frame_index),
                "camera": camera_key,
            },
        )


class KittiPCImageDataset(OutdoorPCImageDataset):
    def __init__(self, opt, mode, is_front=False):
        opt.dataset_type = "kitti"
        data_source = KittiOutdoorDataSource(os.path.expanduser(opt.data_path), mode)
        super().__init__(opt, mode, data_source=data_source, is_front=is_front)
