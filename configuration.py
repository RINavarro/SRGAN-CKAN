"""Strict configuration for the research entry point."""
import math
from pathlib import Path
import yaml


def load_config(path):
    path = Path(path)
    cfg = yaml.safe_load((path.parent / 'base.yaml').read_text())
    if path.name != 'base.yaml':
        override = yaml.safe_load(path.read_text())
        def merge(a, b):
            for k, v in b.items():
                if k not in a:
                    raise ValueError(f'Unknown configuration key: {k}')
                if isinstance(a[k], dict):
                    merge(a[k], v)
                else:
                    a[k] = v
        merge(cfg, override)
    m = cfg['model']
    scale = m['residual_scale']
    if type(scale) not in (int, float) or not math.isfinite(scale) or not 0 < scale <= 1:
        raise ValueError('residual_scale must be in (0, 1]')
    n = m['residual_blocks']
    if len(m['operators']) != n or len(m['degrees']) != n:
        raise ValueError('One operator and degree per residual block required')
    if any(k not in ('cnn', 'linear', 'spline') for k in m['operators'] + [m['external']]):
        raise ValueError('Invalid operator')
    if any(type(d) is not int or d < 1 for d in m['degrees']):
        raise ValueError('Invalid degree')
    if m['normalization'] not in ('none', 'in'):
        raise ValueError('Use none or instance norm with residual checkpointing')
    if m['scale'] not in (2,4,8) or cfg['data']['hr_size'] % m['scale']:
        raise ValueError('Invalid scale/HR size')
    if cfg['data']['hr_size'] < 32:
        raise ValueError('HR size must be >=32')
    if cfg['training']['precision'] not in ('fp32','bf16'):
        raise ValueError('Invalid precision')
    return cfg


def build_generator(cfg):
    from models.Generator import Generator
    m = cfg['model']
    return Generator(num_residual_blocks=m['residual_blocks'], channels=m['channels'],
        scale_factor=m['scale'], norm=m['normalization'], spline_degrees=m['degrees'],
        residual_operators=m['operators'], external_operators=dict.fromkeys(
            ('initial','post_residual','upsampling','final'), m['external']),
        grid_size=m['grid_size'], grid_range=tuple(m['grid_range']),
        basis_backend=m['basis_backend'], projector_chunk_size=m['projector_chunk_size'],
        chunk_pixels=m['chunk_pixels'], checkpoint_chunks=m['checkpoint_chunks'],
        checkpoint_final=m['checkpoint_final'], residual_checkpointing=m['residual_checkpointing'],
        residual_scale=m.get('residual_scale', 1.0))
