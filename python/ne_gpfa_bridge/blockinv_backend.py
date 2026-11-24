"""Pinned BlockInverseGPFA; numeric state only, never pickle or live handles."""
import time
import warnings
import numpy as np
from .common import PINS, seeded, trials_from_matrix, verify_result, require_dependency

def _package(model, trials):
    # Recompute with the final M-step parameters (upstream's cached E-step
    # trajectories precede that last update).
    seq, score = model.predict(trials, returned_data=["Z_mu", "Z_mu_orth", "Z_cov"])
    return {
        "native": np.concatenate(list(seq["Z_mu"]), axis=1),
        "latent": np.concatenate(list(seq["Z_mu_orth"]), axis=1),
        "covariance": np.concatenate(list(seq["Z_cov"]), axis=2),
        "C": model.C_, "R": model.R_, "d": model.d_[:, None],
        "orthTransform": model.OrthTrans_, "orthLoadings": model.Corth_,
        "timescaleMs": np.array([k.k1.k2.length_scale * 1000 for k in model.gp_kernel]),
        "score": float(score),
    }

def fit(values, lengths, options):
    require_dependency('blockinv')
    from blockinvgpfa import BlockInvGPFA
    from .blockinv_em import fit_em
    class ControlledBlockInverse(BlockInvGPFA):
        def _em(self, observations):
            return fit_em(self, observations, options)
    dimension = int(options["dimension"])
    trials = trials_from_matrix(values, lengths, dimension)
    if np.linalg.matrix_rank(np.cov(values)) < values.shape[0]:
        raise ValueError("BlockInverseGPFA requires full-rank observation covariance; check duplicate units and sample count.")
    start = time.perf_counter()
    with seeded(int(options["seed"])), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = ControlledBlockInverse(z_dim=dimension, bin_size=options["binWidthMs"]/1000,
                            em_tol=options["tolerance"], em_max_iters=int(options["maxIterations"]),
                            min_var_frac=options["minVarFraction"], freq_ll=1,
                            verbose=int(options["verbose"]))
        model.fit(trials, use_cut_trials=options["gpfaBackend"]["useCutTrials"])
        result = _package(model, trials)
    ll = np.asarray(model.fit_info_["log_likelihoods"])
    certificate = model.fit_info_["convergence"]
    monotone = bool(model.fit_info_["monotoneLikelihood"])
    converged = bool(certificate["accepted"])
    result["diagnostics"] = {
        "backend": "blockinv", "commit": PINS["blockinv"], "completed": True,
        "converged": converged, "status": certificate["reason"], "convergence": certificate,
        "iterations": len(model.fit_info_["iteration_time"]), "logLikelihood": ll.tolist(), "finalLogLikelihood": result["score"],
        "monotoneLikelihood": monotone, "warnings": [str(w.message) for w in caught],
        "device": "cpu", "precision": "float64", "fitSeconds": time.perf_counter()-start,
        "effectiveLatentDim": dimension, "latentConvention": "orthonormalized posterior mean",
        "kernelInitialization": "upstream default: RBF 100 ms; fixed GP noise 0.001",
    }
    return verify_result(result, trials, dimension)

def infer(values, lengths, options, state):
    require_dependency('blockinv')
    from blockinvgpfa import BlockInvGPFA
    from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
    dimension = int(options["dimension"])
    trials = trials_from_matrix(values, lengths)
    kernels = [ConstantKernel(.999, constant_value_bounds="fixed") *
               RBF(float(t)/1000) + ConstantKernel(.001, constant_value_bounds="fixed") *
               WhiteKernel(1, noise_level_bounds="fixed")
               for t in np.asarray(state["timescaleMs"]).reshape(-1)]
    model = BlockInvGPFA(z_dim=dimension, bin_size=options["binWidthMs"]/1000, gp_kernel=kernels)
    for key, attr in (("C", "C_"), ("R", "R_"), ("orthTransform", "OrthTrans_"), ("orthLoadings", "Corth_")):
        setattr(model, attr, np.asarray(state[key]))
    model.d_ = np.asarray(state["d"]).reshape(-1)
    model.notes_ = {"learnKernelParams": True, "RforceDiagonal": True}
    return verify_result(_package(model, trials), trials, dimension)

