"""Coarse-grained MATLAB boundary using temporary MAT files and plain metadata."""
import json
from .common import backend_info

def info_json():
    return json.dumps(backend_info())


def release_cuda_cache_json(device):
    """Release unused model allocations between independent worker tasks.

    Only empty the allocator cache after the full MATLAB task has completed.
    Active tensors and the CUDA context remain owned by the Python process.
    """
    import gc
    import torch
    gc.collect()
    torch.cuda.synchronize(device)
    with torch.cuda.device(device):
        torch.cuda.empty_cache()
    return json.dumps({"allocatedBytes": torch.cuda.memory_allocated(device),
                       "reservedBytes": torch.cuda.memory_reserved(device)})

def run_mat(input_path, output_path, backend, mode="fit"):
    from scipy.io import loadmat, savemat
    from . import blockinv_backend, mgplvm_backend
    data = loadmat(str(input_path), squeeze_me=False)
    options = json.loads(str(data["optionsJson"].item()))
    if backend == "blockinv":
        if mode == "fit":
            result = blockinv_backend.fit(data["values"], data["lengths"], options)
        elif mode == "infer":
            result = blockinv_backend.infer(data["values"], data["lengths"], options, data)
        else:
            raise ValueError("Unknown operation.")
    elif backend == "mgplvm" and mode == "fit":
        result = mgplvm_backend.fit(data["values"], data["lengths"], options)
    elif backend == "mgplvm" and mode == "infer":
        result = mgplvm_backend.infer(data["values"], data["lengths"], options, data)
    else:
        raise ValueError("Unsupported backend/operation.")
    if "diagnostics" in result:
        result["diagnostics"]["dependencies"] = backend_info()
        result["diagnosticsJson"] = json.dumps(result.pop("diagnostics"))
    savemat(str(output_path), result, do_compression=False, oned_as="row")

