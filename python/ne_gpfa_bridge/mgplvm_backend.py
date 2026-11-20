"""Euclidean Gaussian bGPFA using the pinned upstream tutorial construction."""
import hashlib
import time
import warnings
import numpy as np
from .common import PINS, seeded, trials_from_matrix, verify_result, require_dependency

INFER_DEFAULTS = {"inferMaxSteps": 500, "inferLearningRate": .05, "inferBurnin": 20,
                  "inferMcSamples": 5, "inferTolerance": 1e-4, "scoreMcSamples": 32}

def _generative_state(model, order):
    """Numeric fitted population model; excludes the per-trial latent posterior."""
    to_np = lambda x: x.detach().cpu().numpy()
    obs = model.obs
    return {
        "qMu": to_np(obs.q_mu), "qSqrt": to_np(obs.q_sqrt),
        "scale": to_np(obs.scale).reshape(-1), "dimScale": to_np(obs.dim_scale).reshape(-1),
        "neuronScale": to_np(obs.neuron_scale).reshape(-1),
        "sigmaRaw": to_np(obs.likelihood._sigma).reshape(-1),
        "ell": to_np(model.lat_dist.ell).reshape(-1),
        "order": np.asarray(order, dtype=int), "formatVersion": 1,
    }

def _resolve_runtime(torch, cfg):
    device = cfg["device"]
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable. Install a compatible CUDA PyTorch wheel or choose cpu.")
        device = str(torch.device(device if ":" in device else "cuda:0"))
    dtype = {"float64": torch.float64, "float32": torch.float32}[cfg["precision"]]
    return device, dtype

def _import_mgplvm(torch):
    # Upstream import sets a global dtype; preserve the caller's setting.
    old_dtype = torch.get_default_dtype()
    try:
        import mgplvm as mgp
    finally:
        torch.set_default_dtype(old_dtype)
    return mgp

def fit(values, lengths, options):
    require_dependency('mgplvm')
    import torch
    # Upstream import sets a global dtype; preserve the caller's setting.
    old_dtype = torch.get_default_dtype()
    try:
        import mgplvm as mgp
    finally:
        torch.set_default_dtype(old_dtype)
    dimension = int(options["dimension"])
    trials = trials_from_matrix(values, lengths, dimension, equal=True)
    cfg = options["gpfaBackend"]
    device = cfg["device"]
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable. Install a compatible CUDA PyTorch wheel or choose cpu.")
        device = str(torch.device(device if ":" in device else "cuda:0"))
    dtype = {"float64": torch.float64, "float32": torch.float32}[cfg["precision"]]
    Y = np.stack(trials).astype(np.float64 if dtype == torch.float64 else np.float32)
    n_trials, n_units, n_bins = Y.shape
    start = time.perf_counter()
    started_unix = time.time()
    devices = [torch.device(device).index or 0] if device.startswith("cuda") else []
    rng_devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    try:
        with seeded(int(options["seed"])), torch.random.fork_rng(devices=rng_devices), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            torch.set_default_dtype(dtype)
            torch.manual_seed(int(options["seed"]))
            if devices:
                torch.cuda.manual_seed_all(int(options["seed"]))
                torch.cuda.reset_peak_memory_stats(device)
            # Upstream allocates intermediate random tensors without device
            # arguments. This scoped context keeps the complete fit on device.
            with torch.device(device):
                data = torch.as_tensor(Y, dtype=dtype, device=device)
                ts = torch.arange(n_bins, dtype=dtype)[None, None, :].repeat(n_trials, 1, 1)
                manif = mgp.manifolds.Euclid(n_bins, dimension)
                latent = mgp.rdist.GP_circ(manif, n_bins, n_trials, ts, _scale=1,
                                         ell=float(options["startTauMs"]/options["binWidthMs"]))
                likelihood = mgp.likelihoods.Gaussian(n_units, Y=Y, d=dimension)
                model = mgp.models.Lvgplvm(n_units, n_bins, dimension, n_trials, latent,
                                          mgp.lpriors.Null(manif), likelihood, Y=Y,
                                          learn_scale=False, ard=cfg["ard"], rel_scale=1).to(device=device, dtype=dtype)
                def check_loss(_model, _step, loss):
                    if not np.isfinite(loss):
                        raise RuntimeError("Nonfinite bGPFA objective; inspect precision, data and learning rate.")
                    return False
                history = mgp.optimisers.svgp.fit(
                    data, model, max_steps=int(options["maxIterations"]),
                    burnin=int(cfg["burnin"]), n_mc=int(cfg["mcSamples"]),
                    lrate=cfg["learningRate"], print_every=50 if options["verbose"] else np.nan,
                    stop=check_loss)
                with torch.no_grad():
                    z = model.lat_dist.lat_mu.transpose(-1, -2)
                    scales = model.obs.dim_scale.flatten()
                    order = torch.argsort(scales, descending=True, stable=True)
                    C = (model.obs.prms[0][0] * (model.obs.scale * scales)[None, :])[:, order]
                    z = z[:, order, :]
                    to_np = lambda x: x.detach().cpu().numpy()
                    c, native = to_np(C), np.concatenate(list(to_np(z)), axis=1)
                    relevance = to_np(scales[order])
                    tau = to_np(model.lat_dist.ell.flatten()[order]) * options["binWidthMs"]
                    noise = to_np(model.obs.likelihood.sigma).reshape(-1)**2
                    ordering = to_np(order).astype(int)+1
                    generative = _generative_state(model, to_np(order))
                if devices:
                    torch.cuda.synchronize(device)
            result = {"C": c, "R": np.diag(noise), "d": np.zeros((n_units, 1)),
                      "native": native, "latent": native, "orthTransform": np.eye(dimension),
                      "orthLoadings": c, "covariance": np.empty((0, 0)),
                      "timescaleMs": tau, "score": np.nan, "generative": generative}
            result["diagnostics"] = {
                "backend": "mgplvm", "commit": PINS["mgplvm"], "completed": True,
                "converged": False, "status": "fixed_budget_completed_convergence_not_assessed",
                "iterations": len(history), "objective": [float(x) for x in history],
                "objectiveDefinition": "upstream normalized negative ELBO with KL burn-in",
                "ardScales": relevance.tolist(), "dimensionOrder": ordering.tolist(),
                "effectiveLatentDim": int(np.sum(relevance >= cfg["ardThreshold"]*relevance.max())),
                "effectiveDimensionRule": "prior scale >= ardThreshold * maximum scale; diagnostic only",
                "latentConvention": "posterior mean ordered by descending ARD prior scale; not orthogonalized",
                "device": device, "precision": cfg["precision"], "fitSeconds": time.perf_counter()-start,
                "fitStartedUnix": started_unix, "fitFinishedUnix": time.time(),
                "warnings": [str(w.message) for w in caught],
                "peakAllocatedBytes": torch.cuda.max_memory_allocated(device) if devices else 0,
                "timescaleMs": tau.tolist(),
            }
    finally:
        torch.set_default_dtype(old_dtype)
    return verify_result(result, trials, dimension)

def _frozen_digest(model):
    """Digest of every fitted generative tensor; per-trial latent posterior excluded."""
    digest = hashlib.sha256()
    for key, tensor in sorted(model.state_dict().items()):
        # lat_dist._ell is the fitted GP timescale; the other lat_dist tensors belong to the trials.
        if key.startswith("lat_dist.") and not key.endswith("_ell"):
            continue
        digest.update(key.encode()+b"\0")
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()

def infer(values, lengths, options, state):
    """Test-time variational latent inference with every fitted parameter frozen.

    Only the test trials' latent variational parameters are optimized. Likelihood
    terms of unobserved units are excluded by upstream ``neuron_idxs``, and their
    rows are zeroed here, so target-unit activity cannot reach inference or the
    stopping rule.
    """
    require_dependency('mgplvm')
    import torch
    mgp = _import_mgplvm(torch)
    old_dtype = torch.get_default_dtype()
    cfg = dict(options["gpfaBackend"])
    steps = {key: cfg.get(key, default) for key, default in INFER_DEFAULTS.items()}
    device, dtype = _resolve_runtime(torch, cfg)
    dimension = int(options["dimension"])
    trials = trials_from_matrix(values, lengths, None, equal=True)
    n_trials = len(trials)
    n_units, n_bins = trials[0].shape
    observed = np.asarray(state["observed"]).reshape(-1).astype(bool)
    if observed.size != n_units or not observed.any():
        raise ValueError("Observed-unit mask must select at least one retained unit.")
    obs_idx = np.flatnonzero(observed).tolist()
    Y = np.stack(trials).astype(np.float64 if dtype == torch.float64 else np.float32)
    Y[:, ~observed, :] = 0.0
    order = np.asarray(state["order"]).reshape(-1).astype(int)
    seed = int(options["seed"])
    devices = [torch.device(device).index or 0] if device.startswith("cuda") else []
    rng_devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    losses = []

    def stop(_model, _step, loss):
        if not np.isfinite(loss):
            raise RuntimeError("Nonfinite test-time bGPFA objective; inspect data, precision and learning rate.")
        losses.append(loss)
        window = 25
        tolerance = float(steps["inferTolerance"])
        if tolerance > 0 and len(losses) >= 2*window:
            before = np.mean(losses[-2*window:-window])
            after = np.mean(losses[-window:])
            return bool(abs(before-after) <= tolerance*max(1.0, abs(before)))
        return False

    start = time.perf_counter()
    try:
        with seeded(seed), torch.random.fork_rng(devices=rng_devices), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            torch.set_default_dtype(dtype)
            torch.manual_seed(seed)
            if devices:
                torch.cuda.manual_seed_all(seed)
                torch.cuda.reset_peak_memory_stats(device)
            with torch.device(device):
                tensor = lambda name, shape: torch.as_tensor(
                    np.asarray(state[name]), dtype=dtype, device=device).reshape(shape)
                ts = torch.arange(n_bins, dtype=dtype)[None, None, :].repeat(n_trials, 1, 1)
                manif = mgp.manifolds.Euclid(n_bins, dimension)
                latent = mgp.rdist.GP_circ(manif, n_bins, n_trials, ts, _scale=1,
                                         ell=tensor("ell", (1, dimension, 1)))
                likelihood = mgp.likelihoods.Gaussian(n_units, sigma=tensor("sigmaRaw", (n_units,)))
                model = mgp.models.Lvgplvm(
                    n_units, n_bins, dimension, n_trials, latent, mgp.lpriors.Null(manif), likelihood,
                    ard=cfg["ard"], learn_scale=False, rel_scale=1,
                    q_mu=tensor("qMu", (1, n_units, dimension)),
                    q_sqrt=tensor("qSqrt", (1, n_units, dimension, dimension)),
                    scale=tensor("scale", (1,)), dim_scale=tensor("dimScale", (dimension,)),
                    neuron_scale=tensor("neuronScale", (n_units,))).to(device=device, dtype=dtype)
                for parameter in model.parameters():
                    parameter.requires_grad = False
                for name in ("_nu", "_scale", "_c"):
                    getattr(model.lat_dist, name).requires_grad = True
                before = _frozen_digest(model)
                data = torch.as_tensor(Y, dtype=dtype, device=device)
                history = mgp.optimisers.svgp.fit(
                    data, model, max_steps=int(steps["inferMaxSteps"]), burnin=int(steps["inferBurnin"]),
                    n_mc=int(steps["inferMcSamples"]), lrate=float(steps["inferLearningRate"]),
                    print_every=np.nan, stop=stop, neuron_idxs=obs_idx)
                after = _frozen_digest(model)
                if before != after:
                    raise RuntimeError("Frozen generative parameters changed during test-time inference.")
                with torch.no_grad():
                    lik, kl = model.elbo(data, int(steps["scoreMcSamples"]), neuron_idxs=obs_idx)
                    # elbo() charges the loading posterior's KL, a training-data term, to every call.
                    loading_kl = model.obs.prior_kl().sum(-2)[obs_idx]
                    elbo = float((lik + loading_kl).sum(-1).sub(kl).mean())
                    z = model.lat_dist.lat_mu.transpose(-1, -2)[:, order, :]
                    native = np.concatenate(list(z.detach().cpu().numpy()), axis=1)
                if devices:
                    torch.cuda.synchronize(device)
            n_scalars = n_trials*n_bins*len(obs_idx)
            result = {"native": native, "latent": native, "covariance": np.empty((0, 0)), "score": elbo}
            result["diagnostics"] = {
                "backend": "mgplvm", "commit": PINS["mgplvm"], "completed": True,
                "converged": len(history) < int(steps["inferMaxSteps"]),
                "status": "test_latent_optimization_stopped_on_tolerance" if len(history) < int(steps["inferMaxSteps"])
                          else "test_latent_optimization_reached_step_limit",
                "inferSteps": len(history), "objective": [float(x) for x in history],
                "frozenParametersUnchanged": True, "generativeStateSha256": before,
                "elbo": elbo, "elboPerObservation": elbo/n_scalars, "nObservedUnits": len(obs_idx),
                "device": device, "precision": cfg["precision"], "inferSeconds": time.perf_counter()-start,
                "inferenceOptions": steps, "warnings": [str(w.message) for w in caught],
                "peakAllocatedBytes": torch.cuda.max_memory_allocated(device) if devices else 0,
            }
    finally:
        torch.set_default_dtype(old_dtype)
    if native.shape != (dimension, n_trials*n_bins) or not np.all(np.isfinite(native)):
        raise RuntimeError("Invalid test-time latent trajectory shape/values from upstream.")
    return result

