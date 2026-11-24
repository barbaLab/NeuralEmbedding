"""Deterministic numerical stability policy for stochastic training diagnostics."""
import numpy as np


class FitStability:
    def __init__(self, tolerance, parameter_tolerance, window):
        self.tolerance = float(tolerance)
        self.parameter_tolerance = float(parameter_tolerance)
        self.window = int(window)
        self.previous = None
        self.stable = 0
        self.accepted = False
        self.checks = []

    def update(self, objectives, parameters, step, eligible):
        objectives = np.asarray(objectives, dtype=float)
        parameters = [np.asarray(x, dtype=float).copy() for x in parameters]
        if objectives.ndim != 1 or not len(objectives) or not parameters:
            raise RuntimeError("Empty or malformed convergence monitor state.")
        if not np.all(np.isfinite(objectives)) or any(not np.all(np.isfinite(x)) for x in parameters):
            raise RuntimeError("Nonfinite full-objective or parameter stability check.")
        objective_change = parameter_change = None
        if self.previous is not None:
            old_objectives, old_parameters = self.previous
            if objectives.shape != old_objectives.shape or len(parameters) != len(old_parameters) or any(a.shape != b.shape for a,b in zip(parameters, old_parameters)):
                raise RuntimeError("Parameter schema changed during convergence monitoring.")
            objective_change = float(np.max(np.abs(objectives-old_objectives)/np.maximum(1., np.abs(old_objectives))))
            parameter_change = max(float(np.linalg.norm(a-b)/max(1., np.linalg.norm(b)))
                                   for a, b in zip(parameters, old_parameters))
        stable = (eligible and objective_change is not None and
                  objective_change <= self.tolerance and parameter_change <= self.parameter_tolerance)
        self.stable = self.stable+1 if stable else 0
        self.accepted = self.stable >= self.window
        self.checks.append(dict(step=int(step), fullObjective=objectives.tolist(), eligible=bool(eligible),
                                relativeObjectiveChange=objective_change,
                                relativeParameterChange=parameter_change, stableChecks=self.stable))
        # Never compare a full-weight check to a burn-in phase as one stable step.
        self.previous = (objectives.copy(), parameters) if eligible else None
        return self.accepted
