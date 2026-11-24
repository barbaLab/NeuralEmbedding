"""Workstation tests of numerical acceptance; no imports of Torch/upstream fits."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np

spec = importlib.util.spec_from_file_location("fit_stability", Path(__file__).resolve().parents[1]/"ne_gpfa_bridge"/"fit_stability.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class StabilityTests(unittest.TestCase):
    def test_burnin_and_budget_are_not_convergence(self):
        monitor = module.FitStability(1e-4,1e-3,3)
        for step in range(100):
            self.assertFalse(monitor.update([1.,2.],[np.ones(2)],step,False))
        self.assertFalse(monitor.update([1.,2.],[np.ones(2)],101,True))

    def test_full_objective_and_parameters_must_both_stabilize(self):
        monitor = module.FitStability(1e-4,1e-3,3)
        monitor.update([1.,2.],[np.ones(2)],1,True)
        self.assertFalse(monitor.update([1.,2.],[2*np.ones(2)],2,True))
        for step in (3,4):
            self.assertFalse(monitor.update([1.,2.],[2*np.ones(2)],step,True))
        self.assertTrue(monitor.update([1.,2.],[2*np.ones(2)],5,True))

    def test_one_mc_bank_cannot_hide_instability_in_the_other(self):
        monitor = module.FitStability(1e-4,1e-3,1)
        monitor.update([1.,2.],[np.ones(2)],1,True)
        self.assertFalse(monitor.update([1.,3.],[np.ones(2)],2,True))

    def test_nonfinite_and_changed_schema_fail_closed(self):
        monitor = module.FitStability(1e-4,1e-3,3)
        with self.assertRaises(RuntimeError):
            monitor.update([np.nan],[np.ones(2)],1,True)
        monitor.update([1.],[np.ones(2)],1,True)
        with self.assertRaises(RuntimeError):
            monitor.update([1.],[np.ones(3)],2,True)


if __name__ == "__main__":
    unittest.main()
