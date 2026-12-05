"""Training targets for ray consistency, constructed on the sampled points.

Ground-truth geometry is used only to assign loss targets, never to select FPS
points or to compute the model's forward pass.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


@torch.no_grad()
def match_rays_to_points(points_cam, K, img_h, img_w, ray_pixels_uv, max_pixel_dist):
    """Ray -> closest visible point; each point keeps its first matching ray.

    Indices are local to ``points_cam``. Ties select the first point, matching
    datasets.base.find_ray_target_indices_from_camera_points. Compute explicit
    FP32 squared pixel distances: cdist's matrix-product shortcut changes ties.
    """
    device = points_cam.device
    empty = torch.empty(0, device=device, dtype=torch.long)
    if points_cam.shape[0] == 0 or ray_pixels_uv.shape[0] == 0:
        return empty, empty
    with torch.autocast(device_type=device.type, enabled=False):
        points = points_cam.float()
        pixels = ray_pixels_uv.to(device=device, dtype=torch.float32)
        projected = (K.to(device=device, dtype=torch.float32) @ points.T).T
        uv = projected[:, :2] / projected[:, 2:3].clamp_min(1e-6)
        visible = ((points[:, 2] > 1e-6)
                   & (uv[:, 0] >= 0) & (uv[:, 0] < img_w)
                   & (uv[:, 1] >= 0) & (uv[:, 1] < img_h))
        point_ids = visible.nonzero(as_tuple=True)[0]
        if point_ids.numel() == 0:
            return empty, empty
        uv = uv[point_ids]
        # Chunking bounds temporary memory even when FPS is disabled.
        nearest, distances = [], []
        for start in range(0, len(pixels), 32):
            chunk = pixels[start:start + 32]
            du = chunk[:, 0, None] - uv[None, :, 0]
            dv = chunk[:, 1, None] - uv[None, :, 1]
            distance, index = (du.square() + dv.square()).min(dim=1)
            nearest.append(index)
            distances.append(distance)
        keep = torch.cat(distances) <= float(max_pixel_dist) ** 2
        ray_ids = keep.nonzero(as_tuple=True)[0]
        matched_points = point_ids[torch.cat(nearest)[keep]]
        # np.unique(..., return_index=True) semantics: smallest ray index,
        # not the closest ray or the closest-depth point.
        first_ray = torch.full((len(points),), len(pixels), device=device, dtype=torch.long)
        first_ray.scatter_reduce_(0, matched_points, ray_ids, reduce='amin', include_self=True)
        unique_points = (first_ray < len(pixels)).nonzero(as_tuple=True)[0]
        return unique_points, first_ray[unique_points]


@torch.no_grad()
def build_post_fps_ray_targets(batch, out):
    """Return FP32 directions and a mask aligned with ``out['pred_all']``.

    Match using raw camera-frame GT coordinates, the crop/flip-adjusted
    intrinsics, and the actual image token grid. Each matched point is supervised
    by its own GT direction, not the matched token-center direction. Matching
    and the image tokenizer's ray embeddings are unchanged. Batch boundaries
    come from sampled offsets; idx_ds remains a global input-cloud index.
    """
    idx = out['idx_ds'].long()
    device = idx.device
    ray_map = batch['ray_map_cam']
    K = batch['K_full']
    if ray_map.ndim != 4 or ray_map.shape[1] != 3:
        raise ValueError('ray_map_cam must be [B,3,H,W].')
    B, _, H, W = ray_map.shape
    if K.shape != (B, 3, 3):
        raise ValueError('K_full must contain one 3x3 matrix per image.')
    token_h, token_w = (int(v) for v in out['image_hw'])
    if token_h <= 0 or token_w <= 0:
        raise ValueError('image_hw must contain positive token grid dimensions.')
    ends = out['offset_ds'].detach().cpu().tolist()
    input_ends = batch['offset'].detach().cpu().tolist()
    if (len(ends) != B or len(input_ends) != B or not ends
            or ends[-1] != idx.numel()
            or any(end < start for start, end in zip([0] + ends[:-1], ends))):
        raise ValueError('Sampled offsets must partition idx_ds into one segment per image.')
    gt = batch['pc_points_gt_cam_raw']
    if gt.ndim != 2 or gt.shape[1] != 3 or input_ends[-1] != len(gt):
        raise ValueError('Raw camera-frame GT must align with input offsets.')
    targets = torch.zeros((len(idx), 3), device=device, dtype=torch.float32)
    valid = torch.zeros(len(idx), device=device, dtype=torch.bool)
    with torch.autocast(device_type=device.type, enabled=False):
        # Compute token centers and half-diagonal matching radius.
        ys = (torch.arange(token_h, device=device, dtype=torch.float32) + .5) * (H / token_h) - .5
        xs = (torch.arange(token_w, device=device, dtype=torch.float32) + .5) * (W / token_w) - .5
        yy, xx = torch.meshgrid(ys, xs, indexing='ij')
        pixels = torch.stack((xx.flatten(), yy.flatten()), dim=-1)
        radius = .5 * math.hypot(H / token_h, W / token_w)
        start = input_start = 0
        for b, end in enumerate(ends):
            sample_idx = idx[start:end]
            if torch.any((sample_idx < input_start) | (sample_idx >= input_ends[b])):
                raise ValueError('idx_ds crosses an input batch boundary.')
            sampled_gt = gt.index_select(0, sample_idx)
            point_ids, _ = match_rays_to_points(
                sampled_gt, K[b], H, W, pixels, radius)
            targets[start + point_ids] = F.normalize(
                sampled_gt.index_select(0, point_ids).float(), dim=-1, eps=1e-8)
            valid[start + point_ids] = True
            start, input_start = end, input_ends[b]
    return targets, valid
