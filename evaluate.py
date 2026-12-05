"""Single-GPU evaluation with per-sample errors and poses."""
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from main import (build_bootstrap_parser, load_config_definition, build_parser,
                  canonicalize_voxel_size_args, build_dataset, build_model,
                  collate_image_pc, forward_model, kabsch_rigid_transform,
                  evaluate_pose_prediction)
from utils import move_to_device, seed_everything, read_checkpoint


class IndexedEvaluationDataset(Dataset):
    """Fix CPU augmentation/sampling by original index, independent of workers.

    Python/NumPy use per-index SeedSequence([index]).
    Torch CPU sampling is additionally fixed by base seed + index. CUDA kernels
    may remain nondeterministic. Training sampling is unchanged.
    """
    def __init__(self, dataset, seed, indices=None):
        self.dataset = dataset
        self.seed = int(seed)
        self.indices = list(range(len(dataset))) if indices is None else list(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        original_index = self.indices[index]
        seed = int(np.random.SeedSequence([original_index]).generate_state(1)[0])
        torch_seed = (self.seed + original_index) % (2 ** 32)
        py_state, np_state, torch_state = random.getstate(), np.random.get_state(), torch.get_rng_state()
        try:
            random.seed(seed)
            np.random.seed(seed)
            torch.random.default_generator.manual_seed(torch_seed)
            sample = dict(self.dataset[original_index])
        finally:
            random.setstate(py_state)
            np.random.set_state(np_state)
            torch.set_rng_state(torch_state)
        sample['dataset_index'] = original_index
        sample['sample_seed'] = seed
        sample['torch_seed'] = torch_seed
        return sample


def summarize_records(records):
    indices = [row['dataset_index'] for row in records]
    if len(indices) != len(set(indices)):
        raise ValueError('Duplicate dataset indices in evaluation output.')
    valid = [r for r in records if r['status'] == 'ok' and np.isfinite(r['rte']) and np.isfinite(r['rre'])]
    result = {'total': len(records), 'valid': len(valid), 'failed': len(records) - len(valid),
              'successes': sum(int(r['acc']) for r in valid), 'std_ddof': 0}
    result['accuracy_percent_all_samples'] = 100 * result['successes'] / len(records) if records else None
    for key in ('rte', 'rre'):
        values = np.array([r[key] for r in valid], dtype=np.float64)
        result[key + '_mean_valid'] = float(values.mean()) if len(values) else None
        result[key + '_std_valid'] = float(values.std(ddof=0)) if len(values) else None
    return result


def collate(samples):
    batch = collate_image_pc(samples)
    batch['dataset_index'] = [s['dataset_index'] for s in samples]
    batch['sample_seed'] = [s['sample_seed'] for s in samples]
    batch['torch_seed'] = [s['torch_seed'] for s in samples]
    return batch


def parse_args():
    bootstrap, _ = build_bootstrap_parser().parse_known_args()
    _, defaults, _ = load_config_definition(bootstrap.config, bootstrap.options)
    defaults['config'] = bootstrap.config
    parser = build_parser(defaults)
    parser.add_argument('--checkpoint', required=True, help='Model state_dict or training checkpoint.')
    parser.add_argument('--output', required=True, help='New output directory; existing files are not overwritten.')
    parser.add_argument('--max_samples', type=int, default=0, help='0: full split; positive: subset size.')
    parser.add_argument('--start_index', type=int, default=0)
    parser.add_argument('--eval_batch_size', type=int, default=1)
    args = canonicalize_voxel_size_args(parser.parse_args())
    if args.dataset_type not in ('kitti', 'nuscenes'):
        parser.error('Only KITTI and nuScenes datasets are supported.')
    if args.max_samples < 0 or args.start_index < 0 or args.eval_batch_size < 1:
        parser.error('Invalid sample range or batch size.')
    return args


@torch.no_grad()
def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required by the pointops, sparse-convolution and attention kernels.')
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Output directory is not empty: {output}')
    if not Path(args.checkpoint).is_file():
        raise FileNotFoundError(args.checkpoint)
    seed_everything(args.seed, deterministic=False, benchmark=False)
    dataset = build_dataset(args, 'val')
    stop = min(len(dataset), args.start_index + args.max_samples) if args.max_samples else len(dataset)
    indices = list(range(args.start_index, stop))
    if not indices:
        raise ValueError('Requested evaluation range is empty.')
    records = dataset.data_source.records
    if args.dataset_type == 'kitti':
        pair_ids = [f'{records[i][3]:02d}/{records[i][4]:06d}/{records[i][5]}' for i in indices]
    else:
        pair_ids = [f"{records[i]['split_name']}/{records[i]['filename']}" for i in indices]
    loader = DataLoader(IndexedEvaluationDataset(dataset, args.seed, indices),
                        batch_size=args.eval_batch_size, shuffle=False, num_workers=args.num_workers,
                        collate_fn=collate, pin_memory=True)
    # Full registration checkpoints contain the DINO backbone. Do not
    # require a separate pretrained file or network download when evaluating.
    args.image_pretrained = False
    model = build_model(args).cuda().eval()
    checkpoint = read_checkpoint(args.checkpoint)
    state = checkpoint['model'] if isinstance(checkpoint, dict) and 'model' in checkpoint else checkpoint
    model.load_state_dict(state, strict=True)
    del checkpoint, state
    output.mkdir(parents=True, exist_ok=True)
    (output / 'pair_ids.json').write_text(json.dumps(pair_ids, indent=2))
    metadata = {'status': 'running', 'protocol': 'index-seed-v1',
                'dataset_size': len(dataset), 'requested_samples': len(indices),
                'full_split': indices == list(range(len(dataset))),
                'arguments': vars(args),
                'torch': torch.__version__, 'cuda': torch.version.cuda,
                'gpu': torch.cuda.get_device_name(0), 'missing_keys': 0, 'unexpected_keys': 0}
    (output / 'run.json').write_text(json.dumps(metadata, indent=2))
    rows, transforms, ground_truth = [], [], []
    fields = ['dataset_index', 'pair_id', 'sample_seed', 'torch_seed', 'status', 'rte', 'rre', 'acc', 'error']
    with (output / 'all_errors.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for batch in loader:
            sample_indices = batch.pop('dataset_index')
            sample_seeds = batch.pop('sample_seed')
            torch_seeds = batch.pop('torch_seed')
            batch = move_to_device(batch, torch.device('cuda'))
            out = forward_model(model, batch, args)
            offsets = out['offset_ds'].long().tolist()
            starts = [0] + offsets[:-1]
            src_all = batch['pc_points_input_phys'].index_select(0, out['idx_ds'].long()).double()
            for b, (start, end) in enumerate(zip(starts, offsets)):
                row = dict(dataset_index=sample_indices[b], pair_id=pair_ids[sample_indices[b] - args.start_index],
                           sample_seed=sample_seeds[b], torch_seed=torch_seeds[b],
                           status='ok', rte=None, rre=None, acc=0, error='')
                T_pred = torch.full((4, 4), float('nan'), dtype=torch.float64, device='cuda')
                T_gt = batch['T_cam_from_input'][b].double()
                try:
                    src = src_all[start:end]
                    tgt = out['pred_all'][start:end].double() * batch['pc_scale'][b].double()
                    if end - start < 3 or not torch.isfinite(tgt).all() or not torch.isfinite(src).all():
                        raise ValueError('Too few points or nonfinite coordinates.')
                    rotation, translation = kabsch_rigid_transform(src, tgt)
                    T_pred = torch.eye(4, dtype=torch.float64, device='cuda')
                    T_pred[:3, :3], T_pred[:3, 3] = rotation, translation
                    row['rte'], row['rre'], row['acc'] = evaluate_pose_prediction(args, src, T_gt, T_pred)
                except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                    row['status'] = 'pose_failed'
                    row['error'] = str(exc)
                rows.append(row)
                writer.writerow(row)
                transforms.append(T_pred.cpu().numpy())
                ground_truth.append(T_gt.cpu().numpy())
            stream.flush()
            if len(rows) % 100 == 0 or len(rows) == len(indices):
                print(f'Processed {len(rows)}/{len(indices)}', flush=True)
    if [r['dataset_index'] for r in rows] != indices:
        raise RuntimeError('Incomplete or reordered evaluation coverage.')
    np.savez_compressed(output / 'poses.npz', dataset_index=indices,
                        T_pred=np.stack(transforms), T_gt=np.stack(ground_truth))
    summary = summarize_records(rows)
    summary.update(full_split=metadata['full_split'], protocol=metadata['protocol'])
    (output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False))
    metadata['status'] = 'complete' if summary['failed'] == 0 else 'complete_with_pose_failures'
    (output / 'run.json').write_text(json.dumps(metadata, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
