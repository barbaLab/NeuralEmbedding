"""Workstation regression tests of EM control with prescribed E-step scores.

This isolates initialization, stopping units and rejection/rollback, without
claiming a numerical optimizer test; real recovery is checked by qualification.
"""
import importlib.util
from pathlib import Path
import numpy as np

spec = importlib.util.spec_from_file_location("blockinv_em", Path(__file__).resolve().parents[1]/"ne_gpfa_bridge"/"blockinv_em.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class PrescribedEStep:
    def __init__(self, likelihoods):
        self.C_ = np.array([[1.],[2.]])
        self.d_ = np.array([0.,0.])
        self.R_ = np.eye(2)*.01
        self.gp_kernel = []
        self.min_var_frac = .5
        self.z_dim = 1
        self.bin_size = .02
        self.em_max_iters = 8
        self.notes_ = dict(RforceDiagonal=True, learnKernelParams=False)
        self.scores = iter(likelihoods)
        self.first_noise = None

    def _infer_latents(self, trials):
        if self.first_noise is None:
            self.first_noise = self.R_.copy()
        result = np.empty(1, dtype=[("Z_cov", object), ("Z_mu", object)])
        result[0] = (np.ones((1,1,3)), np.array([[1.,0.,-1.]]))
        return result, next(self.scores)


def options():
    return dict(tolerance=1e-4, gpfaBackend=dict(fitWindow=3, objectiveDecreaseTolerance=1e-6))


def test_floor_precedes_initial_score_and_stopping_uses_post_update_absolute_scale():
    model = PrescribedEStep([-10000., -9999.5, -9999.25, -9999.125])
    module.fit_em(model, [np.array([[0.,1.,2.],[1.,2.,3.]])], options())
    np.testing.assert_allclose(model.first_noise, np.eye(2)*.5)
    certificate = model.fit_info_["convergence"]
    assert certificate["accepted"] and certificate["stableChecks"] == 3
    assert len(model.fit_info_["iteration_time"]) == 3
    assert model.fit_info_["log_likelihoods"][-1] == -9999.125
    assert certificate["initializationFloorUnits"] == [0,1]


def test_material_post_update_drop_rejects_and_restores_previous_parameters():
    model = PrescribedEStep([-100., -110.])
    module.fit_em(model, [np.array([[0.,1.,2.],[1.,2.,3.]])], options())
    assert not model.fit_info_["convergence"]["accepted"]
    assert not model.fit_info_["monotoneLikelihood"]
    np.testing.assert_array_equal(model.C_, [[1.],[2.]])
    np.testing.assert_array_equal(model.d_, [0.,0.])
    np.testing.assert_array_equal(model.R_, np.eye(2)*.5)
    assert len(model.fit_info_["iteration_time"]) == 1


def test_budget_exhaustion_is_not_convergence():
    model = PrescribedEStep([-100., -90.])
    model.em_max_iters = 1
    module.fit_em(model, [np.array([[0.,1.,2.],[1.,2.,3.]])], options())
    assert not model.fit_info_["convergence"]["accepted"]
    assert model.fit_info_["convergence"]["reason"] == "iteration_limit_without_objective_stability"
