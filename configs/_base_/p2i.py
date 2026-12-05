runtime = {'exp_name': 'p2i_nuscenes',
 'exp_dir': '',
 'exp_base_dir': 'runs',
 'resume': '',
 'auto_resume': False,
 'eval_only': False,
 'seed': 3407}

train = {'epochs': 100,
 'batch_size': 16,
 'num_workers': 6,
 'amp': True,
 'grad_clip': 1.0,
 'print_freq': 1}

optimizer = {'optimizer': 'adamw',
 'lr': 0.0001,
 'weight_decay': 1e-06,
 'dino_lr_scale': 0.1}

scheduler = {'warmup_steps': 0, 'min_lr_ratio': 0.01, 'warmup_start_ratio': 0.1}

metric = {'acc_rte_thresh': 2.0, 'acc_rre_thresh': 5.0}

model = {'base_channels': 512,
 'point_in_channels': 4,
 'fps_n': 1500,
 'fps_source': 'input',
 'sparse_downsample_stages': 4,
 'point_voxel_size': 0.006,
 'nhead': 8,
 'dim_feedforward': 512,
 'transformer_layers': 12,
 'dropout': 0.3,
 'dec_hidden_dim': 256,
 'image_pretrained': True,
 'dino_model_name': 'vit_small_patch14_dinov2.lvd142m',
 'dino_checkpoint': 'checkpoints/dinov2_vits14.bin',
 'dino_freeze_backbone': False,
 'dino_trainable_blocks': 2,
 'use_dino_ray_encoding': True,
 'dino_ray_encoding_dim': 128,
 'use_point_abs_encoding': True,
 'point_abs_encoding_dim': 128,
 'point_position_center': 'input'}

loss = {'ray_angle_loss_weight': 100.0}

dataset = {'dataset_type': 'nuscenes',
 'data_path': 'data/nuscenes',
 'img_H': 168,
 'img_W': 322,
 'img_input_mode': 'rgb',
 'pc_scale': 50.0,
 'intensity_divisor': 255.0,
 'point_aug_transform_mode': 'camera_origin',
 'camera_origin_input_frame': 'camera',
 'nuscenes_use_identity_extrinsics': True,
 'train_P_tx_amplitude': 10.0,
 'train_P_ty_amplitude': 0.0,
 'train_P_tz_amplitude': 10.0,
 'train_P_Rx_amplitude': 0.0,
 'train_P_Ry_amplitude': 6.283185307179586,
 'train_P_Rz_amplitude': 0.0,
 'val_P_tx_amplitude': 10.0,
 'val_P_ty_amplitude': 0.0,
 'val_P_tz_amplitude': 10.0,
 'val_P_Rx_amplitude': 0.0,
 'val_P_Ry_amplitude': 6.283185307179586,
 'val_P_Rz_amplitude': 0.0,
 'train_point_limit': 0,
 'val_point_limit': 0}
