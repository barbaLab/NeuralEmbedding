"""NE-owned EM control, derived from pinned BlockInverseGPFA; package unchanged.

Code based on Elephant - Electrophysiology Analysis Toolkit: Copyright (c) 2014-2019, Elephant authors and contributors
Modifications and additions: Copyright (c) 2021-2026 Brooks M. Musangu and Jan Drugowitsch
All rights reserved.


Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.
* Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or other materials provided with the distribution.
* Neither the names of the copyright holders nor the names of the contributors may be used to endorse or promote products derived from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""
from copy import deepcopy
import time
import warnings
import numpy as np


def fit_em(model, trials, options):
    """Enforce feasible initialization, post-update objectives and stable stopping."""
    cfg = options["gpfaBackend"]
    if not model.notes_["RforceDiagonal"]:
        raise ValueError("NE-controlled BlockInverse EM requires diagonal observation noise.")
    window = int(cfg.get("fitWindow", 3))
    tolerance = float(options["tolerance"])
    decrease_tolerance = float(cfg.get("objectiveDecreaseTolerance", 1e-6))
    lengths = np.asarray([x.shape[1] for x in trials])
    values = np.hstack(trials)
    floor = model.min_var_frac*np.diag(np.cov(values))
    initial_noise = np.diag(model.R_).copy()
    model.R_ = np.diag(np.maximum(initial_noise, floor))
    initial_floor = np.flatnonzero(initial_noise < floor).tolist()
    latent, likelihood = model._infer_latents(trials)
    if not np.isfinite(likelihood):
        raise RuntimeError("Nonfinite BlockInverse feasible-initialization likelihood.")
    history, times, relative = [float(likelihood)], [], []
    unique_lengths = np.unique(lengths)
    precomp = {"Tsdt": (np.arange(max(lengths))*model.bin_size)[:, None],
               "Tu": np.empty(len(unique_lengths), dtype=[("nList", object), ("T", int),
                              ("numTrials", int), ("PautoSUM", object)])}
    for j, length in enumerate(unique_lengths):
        indices = np.flatnonzero(lengths == length)
        precomp["Tu"][j] = (indices, length, len(indices), np.zeros((model.z_dim, length, length)))
    stable = 0
    converged = False
    reason = "iteration_limit_without_objective_stability"
    monotone = True
    for iteration in range(model.em_max_iters):
        started = time.perf_counter()
        before = (model.C_.copy(), model.d_.copy(), model.R_.copy(), deepcopy(model.gp_kernel))
        posterior_second = sum(seq["Z_cov"].sum(axis=2)+seq["Z_mu"]@seq["Z_mu"].T for seq in latent)
        means = np.hstack(latent["Z_mu"])
        yz = values@means.T
        sum_z = means.sum(axis=1)[:, None]
        sum_y = values.sum(axis=1)[:, None]
        normal = np.block([[posterior_second, sum_z], [sum_z.T, np.asarray([[lengths.sum()]])]])
        cd = np.linalg.solve(normal.T, np.hstack([yz, sum_y]).T).T
        model.C_, model.d_ = cd[:, :model.z_dim], cd[:, -1]
        d = model.d_[:, None]
        residual = d**2 + ((values*values).sum(axis=1)[:, None]-2*sum_y*d
                          - ((yz-d@sum_z.T)*model.C_).sum(axis=1)[:, None])/lengths.sum()
        model.R_ = np.diag(np.maximum(floor, residual[:, 0]))
        if model.notes_["learnKernelParams"]:
            model._learn_gp_params(latent, precomp)
        candidate_latent, candidate_likelihood = model._infer_latents(trials)
        times.append(time.perf_counter()-started)
        if not np.isfinite(candidate_likelihood):
            raise RuntimeError("Nonfinite BlockInverse post-M-step likelihood.")
        change = float(candidate_likelihood-likelihood)
        scale = max(1., abs(float(likelihood)))
        relative.append(abs(change)/scale)
        history.append(float(candidate_likelihood))
        if change < -decrease_tolerance*scale:
            model.C_, model.d_, model.R_, model.gp_kernel = before
            monotone = False
            reason = "rejected_material_post_update_likelihood_decrease"
            break
        latent, likelihood = candidate_latent, candidate_likelihood
        stable = stable+1 if abs(change)/scale <= tolerance else 0
        if stable >= window:
            converged = True
            reason = "converged_relative_post_update_likelihood"
            break
    certificate = dict(schemaVersion=1, accepted=converged and monotone,
                       criterion="consecutive_relative_full_post_update_objective_changes",
                       relativeTolerance=tolerance, window=window, stableChecks=stable,
                       objectiveDecreaseTolerance=decrease_tolerance,
                       relativeChanges=relative, reason=reason,
                       initializationFloorUnits=initial_floor,
                       driver="NE-blockinv-em-v1")
    model.fit_info_ = dict(iteration_time=times, log_likelihoods=history,
                           convergence=certificate, monotoneLikelihood=monotone)
    if np.any(np.diag(model.R_) <= floor):
        warnings.warn("Private variance floor active in NE-controlled BlockInverse EM.")
    return latent
