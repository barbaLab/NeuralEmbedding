"""Shared boundary validation; observations are already prepared by NE."""
import importlib.metadata as metadata
import json
import platform
import random
import sys
import hashlib
import importlib.util
from pathlib import Path
from contextlib import contextmanager
import numpy as np

PINS = {
    "blockinv": "b2609df108e4a5bb2ba339ac13082813d38bc66a",
    "mgplvm": "497eac61b39bbb8726b61633f6d0019fb7d21a28",
}

def bridge_identity():
    """Identify NE-owned wrapper sources separately from upstream packages."""
    root = Path(__file__).parent
    files = sorted(root.glob('*.py')) + [root / 'dependency-lock.json']
    sources = {p.name: hashlib.sha256(p.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
               for p in files}
    digest = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
    return {'sha256': digest, 'files': sources}

def source_identity(backend):
    lock = json.loads(Path(__file__).with_name('dependency-lock.json').read_text())[backend]
    spec = importlib.util.find_spec(lock['module'])
    if spec is None:
        return {'available': False, 'matchesPin': False, 'commit': '', 'sourceSha256': ''}
    root = Path(spec.origin).parent
    digest = hashlib.sha256()
    for item in sorted(root.rglob('*.py'), key=lambda item: item.relative_to(root).as_posix()):
        digest.update(item.relative_to(root).as_posix().encode()+b'\0')
        digest.update(item.read_bytes().replace(b'\r\n', b'\n'))
    actual = digest.hexdigest()
    matches = actual == lock['sourceSha256']
    return {'available': True, 'matchesPin': matches, 'sourceSha256': actual,
            'commit': lock['commit'] if matches else '', 'modulePath': str(root)}

def require_dependency(backend):
    info = source_identity(backend)
    if not info['available']:
        raise ImportError(f'{backend} is missing. Install python/requirements-gpfa.txt in the configured interpreter.')
    if not info['matchesPin']:
        raise ImportError(f'{backend} source differs from the tested commit. Reinstall python/requirements-gpfa.txt.')
    return info

def backend_info():
    packages = {}
    for name in ("numpy", "scipy", "scikit-learn", "torch", "blockinversegpfa", "mGPLVM"):
        try:
            dist = metadata.distribution(name)
            direct = json.loads(dist.read_text("direct_url.json") or "{}")
            packages[name] = {"version": dist.version,
                             "commit": direct.get("vcs_info", {}).get("commit_id", ""),
                             "source": direct.get("url", "")}
        except metadata.PackageNotFoundError:
            packages[name] = {"version": "", "commit": "", "source": ""}
    report = {"python": platform.python_version(), "executable": sys.executable,
              "packages": packages, "expectedCommits": PINS, "cudaAvailable": False,
              "cudaDeviceCount": 0, "cudaDevices": [],
              "sources": {key: source_identity(key) for key in PINS},
              "bridge": bridge_identity()}
    if packages["torch"]["version"]:
        import torch
        report.update(cudaAvailable=torch.cuda.is_available(),
                      torchVersion=torch.__version__, cudaVersion=torch.version.cuda or "")
        report["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
        if report["cudaAvailable"]:
            report["cudaDeviceCount"] = torch.cuda.device_count()
            for index in range(report["cudaDeviceCount"]):
                properties = torch.cuda.get_device_properties(index)
                report["cudaDevices"].append({"index": index, "name": properties.name,
                                              "uuid": str(getattr(properties, "uuid", "")),
                                              "totalMemoryBytes": properties.total_memory})
    return report

def trials_from_matrix(values, lengths, dimension=None, equal=False):
    if not np.isrealobj(values):
        raise ValueError("Nonfinite or complex observations.")
    values = np.ascontiguousarray(values, dtype=np.float64)
    raw = np.asarray(lengths).reshape(-1)
    if raw.size == 0 or not np.all(np.isfinite(raw)) or np.any(raw != np.floor(raw)) or np.any(raw < 2):
        raise ValueError("Trial lengths must be integers >= 2.")
    lengths = raw.astype(int)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] != lengths.sum():
        raise ValueError("Expected units x sum(trial lengths), with identical unit order.")
    if not np.all(np.isfinite(values)) or not np.isrealobj(values):
        raise ValueError("Nonfinite or complex observations.")
    if equal and np.any(lengths != lengths[0]):
        raise ValueError("This backend requires equal trial lengths; no padding/truncation is performed.")
    if dimension is not None:
        if not 0 < dimension < values.shape[0]:
            raise ValueError("Latent dimension must be positive and smaller than retained units.")
        centered = values - values.mean(axis=1, keepdims=True)
        if np.linalg.matrix_rank(centered) < dimension:
            raise ValueError("Observation rank is below the requested latent dimension.")
    return list(np.split(values, np.cumsum(lengths)[:-1], axis=1))

@contextmanager
def seeded(seed):
    """Avoid changing the caller's NumPy/Python random streams."""
    np_state, random_state = np.random.get_state(), random.getstate()
    np.random.seed(seed)
    random.seed(seed)
    try:
        yield
    finally:
        np.random.set_state(np_state)
        random.setstate(random_state)

def verify_result(result, trials, dimension):
    for key in ("native", "latent"):
        arr = np.asarray(result[key])
        if arr.shape != (dimension, sum(x.shape[1] for x in trials)) or not np.isrealobj(arr) or not np.all(np.isfinite(arr)):
            raise RuntimeError(f"Invalid {key} trajectory shape/values from upstream.")
    for key in ("C", "R", "d", "orthTransform", "orthLoadings"):
        if not np.all(np.isfinite(result[key])):
            raise RuntimeError(f"Nonfinite fitted {key}.")
    return result

