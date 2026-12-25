"""Explicit repeatability profiles and portable tensor-content fingerprints.

Legacy mode preserves the previous random-number/algorithm behavior. Strict
mode is a separately reported protocol, not a claim of bitwise equivalence
to old nondeterministic runs or across different PyTorch/CUDA/hardware.
"""
import hashlib
import importlib.metadata
import os
import platform
import random
import zipfile
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Sampler


def configure_training(seed, mode='legacy'):
    if mode not in ('legacy', 'strict'):
        raise ValueError('REPRO_MODE must be legacy or strict.')
    if mode == 'strict':
        if seed is None:
            raise ValueError('Strict repeatability requires an explicit training seed.')
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        # Explicit math attention rather than switching fused CUDA kernels.
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def loader_randomness(seed, split):
    offsets = {'train': 1000003, 'val': 2000003, 'test': 3000003}
    generator = torch.Generator().manual_seed(int(seed)+offsets[split])
    return {'generator': generator, 'worker_init_fn': seed_worker}


class IsolatedLegacyRandomSampler(Sampler):
    """Reproduce RandomSampler(None)'s order using a PRIVATE RNG stream.

    The TRAIN DataLoader's base-seed draw uses this same stream, just as an
    isolated old train loader and RandomSampler both drew from global CPU RNG.
    This does not promise whole-training legacy equivalence: old validation
    loaders also consumed the global stream. Strict-mode validation has its
    own generator, deliberately removing that coupling.
    """
    def __init__(self, dataset, generator):
        self.dataset, self.generator = dataset, generator

    def __len__(self):
        return len(self.dataset)

    def __iter__(self):
        seed = int(torch.empty((), dtype=torch.int64).random_(generator=self.generator).item())
        local = torch.Generator().manual_seed(seed)
        yield from torch.randperm(len(self.dataset), generator=local).tolist()


def tensor_fingerprint(state):
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def runtime_metadata():
    packages = {}
    for package in ('torch', 'torchvision', 'numpy', 'yacs'):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    return {'python': platform.python_version(), 'platform': platform.platform(), 'packages': packages,
            'cuda_runtime': torch.version.cuda, 'cudnn': torch.backends.cudnn.version(),
            'gpu': torch.cuda.get_device_name() if torch.cuda.is_available() else None,
            'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
            'cudnn_benchmark': torch.backends.cudnn.benchmark,
            'cudnn_deterministic': torch.backends.cudnn.deterministic,
            'matmul_tf32': torch.backends.cuda.matmul.allow_tf32,
            'cudnn_tf32': torch.backends.cudnn.allow_tf32,
            'flash_sdp': torch.backends.cuda.flash_sdp_enabled(),
            'memory_efficient_sdp': torch.backends.cuda.mem_efficient_sdp_enabled(),
            'math_sdp': torch.backends.cuda.math_sdp_enabled(),
            'CUBLAS_WORKSPACE_CONFIG': os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
            'PYTHONHASHSEED': os.environ.get('PYTHONHASHSEED'),
            'num_threads': torch.get_num_threads()}


def source_fingerprints():
    root = Path(__file__).resolve().parents[2]
    names = ('tools/train.py', 'configs/defaults.py', 'datasets/__init__.py', 'datasets/JAAD.py',
             'bitrap/modeling/bitrap_np.py', 'bitrap/modeling/tf_bimamba.py', 'bitrap/modeling/scene_encoder.py',
             'bitrap/modeling/attributes_encoder.py', 'bitrap/engine/trainer.py', 'bitrap/layers/loss.py',
             'bitrap/utils/random_initialization.py', 'bitrap/utils/reproducibility.py', 'bitrap/utils/scheduler.py',
             'bitrap/modeling/independent_visual_mamba.py', 'bitrap/utils/scene_cache_audit.py')
    return {name: hashlib.sha256((root/name).read_bytes()).hexdigest() for name in names}


def archive_source(output_directory):
    """Preserve executable sources, not just hashes of mutable working files."""
    root = Path(__file__).resolve().parents[2]
    output = Path(output_directory)/'source_snapshot.zip'
    candidates = [root/'tools/train.py']
    for folder in ('bitrap', 'datasets', 'configs'):
        candidates.extend(path for path in (root/folder).rglob('*')
                          if path.suffix in ('.py', '.yml', '.yaml') and '__pycache__' not in path.parts)
    if (root/'requirements.txt').exists():
        candidates.append(root/'requirements.txt')
    manifest = {}
    with zipfile.ZipFile(output, 'x', compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(set(candidates)):
            name = path.relative_to(root).as_posix()
            payload = path.read_bytes()
            archive.writestr(name, payload)
            manifest[name] = hashlib.sha256(payload).hexdigest()
    return {'archive': output.name, 'files_sha256': manifest,
            'archive_sha256': hashlib.sha256(output.read_bytes()).hexdigest()}
