"""Small, dependency-free Python config loader with Pointcept-style inheritance.

Configuration files are executable Python and should come from trusted sources.
"""
from __future__ import annotations

import ast
from copy import deepcopy
import os
from pathlib import Path
import runpy
import types


CONFIG_ROOT = Path(__file__).resolve().parent / 'configs'
ALIASES = {
    'kitti': 'kitti/p2i.py',
    'nuscenes': 'nuscenes/p2i.py',
}


def resolve_config_path(value=None):
    value = str(value or 'nuscenes').replace('\\', '/')
    alias = value.removeprefix('configs.').removeprefix('configs/').removesuffix('.py')
    if alias in ALIASES:
        return (CONFIG_ROOT / ALIASES[alias]).resolve()
    path = Path(value).expanduser()
    candidates = [path, CONFIG_ROOT.parent / path, CONFIG_ROOT / path]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f'Config not found: {value}')


def merge_config(base, override):
    """Recursively merge dictionaries; `_delete_=True` replaces a dictionary."""
    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict):
            value = deepcopy(value)
            replace = value.pop('_delete_', False)
            if not isinstance(replace, bool):
                raise TypeError('_delete_ must be a boolean.')
            parent = result.get(key, {})
            result[key] = merge_config({} if replace or not isinstance(parent, dict) else parent, value)
        else:
            result[key] = deepcopy(value)
    return result


def _read_config(path, stack=()):
    path = Path(path).resolve()
    if path in stack:
        chain = ' -> '.join(p.name for p in (*stack, path))
        raise ValueError(f'Circular config inheritance: {chain}')
    namespace = runpy.run_path(str(path))
    bases = namespace.get('_base_', [])
    if isinstance(bases, (str, Path)):
        bases = [bases]
    if not isinstance(bases, (list, tuple)):
        raise TypeError(f'{path}: _base_ must be a path or list of paths.')
    result = {}
    for base in bases:
        result = merge_config(result, _read_config(path.parent / base, (*stack, path)))
    values = {k: v for k, v in namespace.items()
              if not k.startswith('_') and not isinstance(v, types.ModuleType) and not callable(v)}
    return merge_config(result, values)


def _parse_value(text):
    special = {'true': True, 'false': False, 'none': None, 'null': None}
    if text.lower() in special:
        return special[text.lower()]
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text


def apply_options(config, options=()):
    result = deepcopy(config)
    for option in options or ():
        if '=' not in option:
            raise ValueError(f'Expected section.key=value, got {option!r}')
        dotted, text = option.split('=', 1)
        keys = dotted.split('.')
        target = result
        for key in keys[:-1]:
            if not isinstance(target, dict) or key not in target:
                raise KeyError(f'Unknown override: {dotted}')
            target = target[key]
        if not isinstance(target, dict) or keys[-1] not in target:
            raise KeyError(f'Unknown override: {dotted}')
        current, value = target[keys[-1]], _parse_value(text)
        if current is not None:
            compatible = (type(value) is type(current) or
                          (isinstance(current, float) and type(value) in (int, float)))
            if not compatible:
                raise TypeError(f'{dotted} expects {type(current).__name__}, got {type(value).__name__}')
        target[keys[-1]] = value
    return result


def load_config(value=None, options=(), *, use_environment=True):
    config = _read_config(resolve_config_path(value))
    allowed = {'runtime', 'train', 'optimizer', 'scheduler', 'loss', 'model', 'dataset', 'metric'}
    unknown = set(config) - allowed
    if unknown:
        raise KeyError(f'Unknown config sections: {sorted(unknown)}. Prefix helper variables with _.')
    if any(not isinstance(v, dict) for v in config.values()):
        raise TypeError('Config sections must be dictionaries.')
    if use_environment:
        paths = [('runtime', 'exp_base_dir', 'P2I_RUNS_DIR'),
                 ('model', 'dino_checkpoint', 'P2I_DINO_CHECKPOINT_PATH')]
        dataset = config.get('dataset', {}).get('dataset_type', '')
        if dataset:
            paths.append(('dataset', 'data_path', f'P2I_{dataset.upper()}_DATA_PATH'))
        for section, key, variable in paths:
            if variable in os.environ and section in config:
                config[section][key] = os.environ[variable]
    return apply_options(config, options)
