"""NE full-tensor Adam training using pinned mGPLVM model/parameter grouping.

Unlike upstream's asymptotic ramps, finite burn-in reaches exactly unit KL
weight and full group learning rates. Convergence is checked against two
fixed-random-number, full-weight ELBO estimates plus parameter stability.
No test-trial data participates in the monitor. This is numerical training
stability, not a global-optimum or biological-validity certificate.
"""
import numpy as np
from .fit_stability import FitStability


def fit_variational(torch, mgp, data, model, options):
    cfg = options["gpfaBackend"]
    burnin = int(cfg["burnin"])
    every = int(cfg.get("fitCheckEvery", 25))
    samples = int(cfg.get("fitMcSamples", 32))
    parameter_tolerance = float(cfg.get("fitParameterTolerance", 1e-3))
    monitor = FitStability(options["tolerance"], parameter_tolerance, cfg.get("fitWindow", 3))
    parameters, hooks = mgp.optimisers.svgp.sort_params(model, lambda gradient: gradient)
    optimizer = torch.optim.Adam(parameters, lr=float(cfg["learningRate"]))
    count = int(data.numel())
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    history = []
    best = np.inf
    plateau = 0
    multiplier = 1.
    rates = []

    def check(step):
        objectives = []
        for offset in (104729, 130363):
            # Preserve the training RNG; use the same independent MC banks at
            # every check, so changing samples cannot masquerade as progress.
            with torch.random.fork_rng(devices=devices), torch.no_grad():
                torch.manual_seed(int(options["seed"])+offset)
                likelihood, kl = model(data, samples)
                objectives.append(float((-likelihood+kl).detach().cpu())/count)
        state = [parameter for parameter in model.parameters() if parameter.requires_grad]
        state = [x.detach().cpu().numpy() for x in state]
        accepted = monitor.update(objectives, state, step, eligible=step > burnin)
        return accepted, float(np.mean(objectives))

    try:
        for index in range(int(options["maxIterations"])):
            ramp = min(1., index/max(1, burnin))
            optimizer.param_groups[0]["lr"] = float(cfg["learningRate"])*multiplier
            optimizer.param_groups[1]["lr"] = float(cfg["learningRate"])*multiplier*ramp
            optimizer.zero_grad(set_to_none=True)
            likelihood, kl = model(data, int(cfg["mcSamples"]))
            loss = -likelihood+ramp*kl
            if not bool(torch.isfinite(loss)):
                raise RuntimeError("Nonfinite bGPFA training loss.")
            loss.backward()
            optimizer.step()
            history.append(float(loss.detach().cpu())/count)
            step = index+1
            if step % every == 0 or step == int(options["maxIterations"]):
                accepted, objective = check(step)
                rates.append(dict(step=step, multiplier=multiplier))
                if options.get("verbose", False):
                    print(f"NE bGPFA step {step}: full loss={objective:.8g}, stable={monitor.stable}")
                if accepted:
                    break
                if step > burnin:
                    if not np.isfinite(best) or objective < best-options["tolerance"]*max(1., abs(best)):
                        best, plateau = objective, 0
                    else:
                        plateau += 1
                    if plateau >= int(cfg.get("fitWindow", 3)):
                        multiplier = max(multiplier*.5, 1e-3)
                        plateau = 0
    finally:
        for hook in hooks:
            hook.remove()
    reason = "converged_full_elbo_and_parameter_stability" if monitor.accepted else "iteration_limit_without_training_stability"
    certificate = dict(schemaVersion=1, accepted=monitor.accepted, reason=reason,
                       criterion="post_finite_burnin_two_common_random_full_elbo_banks_and_parameters",
                       relativeTolerance=float(options["tolerance"]), parameterTolerance=parameter_tolerance,
                       window=monitor.window, checkEvery=every, mcSamples=samples,
                       burninSteps=burnin, checks=monitor.checks, learningRates=rates,
                       driver="NE-mgplvm-fit-v1")
    return history, certificate
