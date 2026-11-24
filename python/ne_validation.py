"""Inspect validation evidence without Java or scientific Python dependencies."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

CUDA_TESTS = {"test_mgplvm_cuda", "test_mgplvm_inference_cuda"}
BRIDGE_TESTS = CUDA_TESTS | {
    "test_trial_contract", "test_blockinv_fit_infer_roundtrip", "test_mgplvm_cpu_and_precision",
    "test_missing_cuda", "test_mgplvm_unequal", "test_dependency_errors", "test_bridge_identity",
    "test_mgplvm_heldout_inference_freezes_generative_model",
    "test_mgplvm_leave_unit_out_has_no_target_leakage", "test_mgplvm_inference_through_mat_boundary",
    "test_blockinv_scores_and_leave_unit_out_use_upstream",
}
FIT_ACCEPTANCE_TESTS = {
    "test_floor_precedes_initial_score_and_stopping_uses_post_update_absolute_scale",
    "test_material_post_update_drop_rejects_and_restores_previous_parameters",
    "test_budget_exhaustion_is_not_convergence",
    "test_burnin_and_budget_are_not_convergence",
    "test_full_objective_and_parameters_must_both_stabilize",
    "test_one_mc_bank_cannot_hide_instability_in_the_other",
    "test_nonfinite_and_changed_schema_fail_closed",
}


def pytest_coverage(file, cuda_available=False, require_cuda=False, required_tests=()):
    cases = ET.parse(file).getroot().findall(".//testcase")
    if not cases:
        raise ValueError("Python test report contains no tests.")
    missing = set(required_tests) - {case.get("name", "") for case in cases}
    if missing:
        raise ValueError(f"Python test report omitted required tests: {sorted(missing)}")
    failures, skips = [], []
    for case in cases:
        name = case.get("name", "")
        if case.find("failure") is not None or case.find("error") is not None:
            failures.append(name)
        skipped = case.find("skipped")
        if skipped is not None:
            reason = skipped.get("message", "") + " " + (skipped.text or "")
            skips.append(dict(name=name, reason=reason.strip()))
    unexpected = [item for item in skips if cuda_available or require_cuda
                  or item["name"] not in CUDA_TESTS
                  or "cuda hardware/runtime unavailable" not in item["reason"].lower()]
    if failures or unexpected or (require_cuda and not cuda_available):
        raise ValueError(f"Incomplete Python validation: failures={failures}, unexpected skips={unexpected}, "
                         f"CUDA available={cuda_available}, CUDA required={require_cuda}.")
    return dict(total=len(cases), passed=len(cases)-len(skips), failed=0,
                skippedCount=len(skips), skipped=skips, cudaAvailable=bool(cuda_available),
                requireCUDA=bool(require_cuda), scope="CPU and CUDA" if cuda_available else "CPU only; CUDA not validated")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("junit")
    parser.add_argument("--report", required=True)
    parser.add_argument("--cuda-available", type=int, choices=[0, 1], default=0)
    parser.add_argument("--require-cuda", type=int, choices=[0, 1], default=0)
    args = parser.parse_args()
    try:
        result = pytest_coverage(args.junit, bool(args.cuda_available), bool(args.require_cuda), BRIDGE_TESTS | FIT_ACCEPTANCE_TESTS)
    except (ValueError, OSError, ET.ParseError) as error:
        Path(args.report).write_text(json.dumps(dict(error=str(error))), encoding="utf-8")
        print(error)
        return 1
    Path(args.report).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
