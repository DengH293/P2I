"""Point positional descriptors with an explicit per-sample centering rule."""
import torch


def sampled_position_encoding(pc_pos_enc, idx_ds, offset_ds, center_mode):
    selected = pc_pos_enc.index_select(0, idx_ds.long())
    if center_mode == 'input':
        return selected
    if center_mode != 'fps':
        raise ValueError(f'Unknown point position center: {center_mode}')
    if selected.shape[0] == 0:
        return selected

    # Keep absolute coordinates and point identities unchanged. Only the
    # relative descriptor is recentered on the points retained by FPS.
    absolute = selected[:, 3:]
    counts = torch.diff(offset_ds, prepend=offset_ds.new_zeros(1)).long()
    batch_ids = torch.repeat_interleave(
        torch.arange(counts.numel(), device=absolute.device), counts,
        output_size=absolute.shape[0],
    )
    centers = absolute.new_zeros((counts.numel(), 3))
    centers.index_add_(0, batch_ids, absolute)
    centers = centers / counts.clamp_min(1).unsqueeze(1)
    relative = absolute - centers.index_select(0, batch_ids)
    return torch.cat([relative, absolute], dim=1)
