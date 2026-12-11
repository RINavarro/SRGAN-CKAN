"""Epoch-boundary persistence and experiment provenance."""
import csv
import hashlib
import json
import platform
import random
import subprocess
from pathlib import Path
import numpy as np
import torch


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def dataset_fingerprint(manifest):
    return fingerprint({k: [(Path(r['path']).name, r['rgb_sha256']) for r in v]
                        for k, v in manifest.items()})


def git(*args):
    return subprocess.check_output(['git', *args], text=True).strip()


def provenance(device):
    return dict(python=platform.python_version(), platform=platform.platform(),
                torch=str(torch.__version__), cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(), device=str(device),
                gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                git=git('rev-parse', 'HEAD'), git_status=git('status', '--porcelain', '--untracked-files=no'))


def atomic_save(state, path):
    tmp = path.with_suffix('.tmp')
    torch.save(state, tmp)
    tmp.replace(path)


def restore_rng(state):
    random.setstate(state['python_rng'])
    np.random.set_state(state['numpy_rng'])
    torch.set_rng_state(state['torch_rng'])
    if state['cuda_rng']:
        torch.cuda.set_rng_state_all(state['cuda_rng'])


def write_reports(out, history):
    fields = list(dict.fromkeys(k for row in history for k in row))
    for name in ('metrics.jsonl', 'metrics.csv', 'summary.json'):
        path = out / name
        tmp = path.with_suffix('.tmp')
        with tmp.open('w') as f:
            if name.endswith('jsonl'):
                for row in history:
                    f.write(json.dumps(row, allow_nan=False) + '\n')
            elif name.endswith('csv'):
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader(); writer.writerows(history)
            else:
                json.dump({'epochs': len(history), 'last': history[-1]}, f, indent=2, allow_nan=False)
        tmp.replace(path)
