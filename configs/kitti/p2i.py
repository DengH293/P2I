"""KITTI configuration: 2 GPUs x 16 samples/GPU, 100 epochs."""
_base_ = ["../_base_/p2i.py"]

runtime = {'exp_name': 'p2i_kitti'}

model = {'point_in_channels': 7,
 'point_voxel_size': 0.0006666666666666668}

loss = {'ray_angle_loss_weight': 0.25}

dataset = {'dataset_type': 'kitti',
 'data_path': 'data/kitti',
 'img_W': 518,
 'pc_scale': 150.0,
 'intensity_divisor': 1.0,
 'nuscenes_use_identity_extrinsics': False}
