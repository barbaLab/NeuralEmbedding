"""Generate the validation page from retained, checksummed results.
Run: python render_record.py runs/20261113-corrections
Requires only Python's standard library. It never recomputes model inference.
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

base = Path(__file__).resolve().parent
sys.path.insert(0, str(base.parents[2] / "python"))
from ne_validation import BRIDGE_TESTS, pytest_coverage
run = (base / sys.argv[1]).resolve()
record = json.loads((run / "run-record.json").read_text())
for artifact in record["artifacts"]:
    file = run / artifact["file"]
    assert hashlib.sha256(file.read_bytes()).hexdigest() == artifact["sha256"], file
summary = json.loads((run / "summary.json").read_text())
bench = json.loads((run / "benchmark" / "benchmark.json").read_text())
core = list(csv.DictReader((run / "matlab-tests.csv").open(newline="")))
assert len(core) == summary["total"]
assert all(row["Passed"] == "1" and row["Failed"] == "0" for row in core)
coverage = pytest_coverage(run / "python-tests.xml", bool(bench["environment"]["cudaAvailable"]),
                           bool(record.get("config", {}).get("requireCUDA", False)), BRIDGE_TESTS)
assert bool(bench["cuda"]["tested"]) == coverage["cudaAvailable"]
concurrency = summary.get("concurrency")
concurrency_text = "Concurrent fitting was not exercised by this run."
if concurrency:
    assert concurrency["status"] == "passed", "Concurrent fitting checks did not pass."
    checks = concurrency["checks"]
    concurrency_text = (
        "Concurrent fitting checks passed for the explicitly selected modes. "
        f"Exclusive GPU: {bool(checks.get('gpuExclusive', False))}; "
        f"shared GPU: {bool(checks.get('gpuShared', False))}; "
        f"multiple GPUs: {bool(checks.get('gpuMultiple', False))}. "
        "Backend interval overlap does not establish simultaneous CUDA kernels or a speedup."
    )
relative = run.relative_to(base).as_posix()
rows = []
for item in bench["records"]:
    rows.append(f'| {item["method"]} | {item["wallSeconds"]:.3f} | {item["minimumCanonicalCorrelation"]:.5f} | {item["iterationsCompleted"]} / {item["maximumIterations"]} | {item["converged"]} |')
cuda = bench["cuda"]
if cuda["tested"]:
    rows.append(f'| GPFA_MGPLVM CUDA | {cuda["wallSeconds"]:.3f} | {cuda["similarityTruth"]:.5f} | {cuda["metadata"]["iterations"]} / 500 | {cuda["metadata"]["converged"]} |')
pairwise = min(min(row) for row in bench["pairwiseSimilarity"])
heldout = bench["heldout"] if isinstance(bench["heldout"], list) else [bench["heldout"]]
for item in heldout:
    assert item["frozenParametersUnchanged"] and item["targetLeakageMaxAbsDifference"] < 1e-8, item["method"]
    assert item["observedPositiveControlChange"] > 1e-3, item["method"]
heldout_rows = [
    f'| {i["method"]} | {i["fitSeconds"]:.3f} | {i["inferSeconds"]:.3f} | {i["scoreSeconds"]:.3f} | '
    f'{i["predictSeconds"]:.3f} | {i["scoreName"]} | {i["scorePerObservation"]:.4f} | '
    f'{i["heldoutSimilarityToTruth"]:.5f} | {i["predictiveR2"]:.4f} | '
    f'{i["targetLeakageMaxAbsDifference"]:.1e} | {i["observedPositiveControlChange"]:.3g} |'
    for i in heldout]
cuda_heldout = bench["cuda"].get("heldout")
if cuda_heldout:
    i = cuda_heldout[0] if isinstance(cuda_heldout, list) else cuda_heldout
    heldout_rows.append(
        f'| {i["method"]} CUDA | {i["fitSeconds"]:.3f} | {i["inferSeconds"]:.3f} | {i["scoreSeconds"]:.3f} | '
        f'{i["predictSeconds"]:.3f} | {i["scoreName"]} | {i["scorePerObservation"]:.4f} | '
        f'{i["heldoutSimilarityToTruth"]:.5f} | {i["predictiveR2"]:.4f} | '
        f'{i["targetLeakageMaxAbsDifference"]:.1e} | {i["observedPositiveControlChange"]:.3g} |')
real = json.loads((run / "real-smoke.json").read_text())
assert all(item["finiteLatents"] and item["savedObjectReplay"] for item in real["records"])
for item in real["records"]:
    if "fitAccepted" in item:
        assert item["metricValid"] == item["fitAccepted"], "Metric acceptance mismatch"
qualification = summary.get("fitQualification")
qualification_text = "This historical run did not run the corrected-driver fit qualification."
if qualification:
    assert qualification["status"] == "passed" and all(case["accepted"] for case in qualification["cases"])
    qualification_text = (
        f"Corrected-driver fit qualification passed {len(qualification['cases'])} requested cases "
        "on the synthetic fixture and one real-data subset within explicit budgets. "
        "See fit-qualification/qualification.json for every attempt, rejection and criterion. "
        "This does not qualify every production session or establish biological validity."
    )
page = f"""# GPFA backend validation record

Generated from [{relative}/run-record.json]({relative}/run-record.json).
Reproduce this page with `python render_record.py {relative}`.
The renderer verifies every recorded artifact checksum before reading results.

Run started: {record["startedUTC"]}; completed: {record["completedUTC"]}.
Branch `{record["branch"]}`, HEAD/base `{record["gitHead"]}` plus the
retained dirty source snapshot. Exact source revision:
`{record["sourceRevision"]}`.

## Evidence and environment

The [source manifest]({relative}/source-manifest.csv),
[source archive]({relative}/source-snapshot.zip), resolved configuration and
artifact checksums identify this run. Private custom adapters are hashed but
omitted from the archive; these synthetic tests do not use them.
MATLAB: {bench["environment"]["matlabVersion"]}.
Python: {bench["environment"]["python"]}; PyTorch
{bench["environment"]["torchVersion"]}; CUDA {bench["environment"]["cudaVersion"]}.
CPU: {bench["hardware"].get("cpuModel", bench["hardware"]["processor"])}.
GPU: {bench["environment"]["gpu"]}.

## Checks actually run

- MATLAB core suite: **{len(core)}/{len(core)} passed**, no failures or incomplete tests;
  [individual results]({relative}/matlab-tests.csv).
- Python validation: **{coverage['passed']}/{coverage['total']} passed**,
  **{coverage['skippedCount']} skipped**. Coverage: **{coverage['scope']}**.
  Float32 recovery, dependency errors and bridge identity are included;
  [JUnit results]({relative}/python-tests.xml).
- [Real-data smoke]({relative}/real-smoke.json): all three backends return finite
  diagnostic trajectories, plot, save/load and replay on the documented subset.
  In corrected-driver records, a valid metric requires an accepted fit.
  Source counts were checked unchanged. Private objects and plots stay local.
- Source mutation checks cover Python, native code and locks; development
  checkout edits do not invalidate source identity. Native modified-source
  rejection, path restoration and compiler-failure cleanup checks passed.
- [Code Analyzer output]({relative}/code-analyzer.json) retains both existing
  findings and the findings for the new code for review.

## Matched synthetic workload

{concurrency_text}

{qualification_text}

18 units, 5 trials, 100 bins/trial, dimension 3, seed 17, float64.
Timings include the ordinary fit/inference boundary and exclude installation.
The maximum budgets match; objectives and convergence differ. These timings
do not establish a speed ranking or numerical equivalence.

| Method | Wall seconds | Minimum canonical correlation to truth | Completed / maximum iterations | Converged |
|---|---:|---:|---:|---|
{chr(10).join(rows)}

Minimum pairwise aligned trajectory similarity: {pairwise:.5f}.
"""
if cuda["tested"]:
    page += f'CPU/CUDA bGPFA similarity: {cuda["similarityCPU"]:.5f}.\n'
page += f"""
## Held-out inference, scoring and prediction

Each model was fitted on trials 1-3 and evaluated on trials 4-5, which were never
passed to `fit`. Fit, inference, scoring and leave-unit-out prediction are timed
separately (seconds; CPU float64 unless marked). Scores are in prepared-observation
space and are comparable only within one backend. The leakage column is the largest
latent difference after adding a large offset to the target units' test activity,
which must be zero; the last column perturbs an observed unit and must be nonzero.

| Method | Fit | Infer | Score | Predict | Score name | Score per observation | Held-out similarity to truth | Predictive R2 | Target leakage | Observed-unit control |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
{chr(10).join(heldout_rows)}

Held-out inference left every fitted model unchanged, and the bGPFA freeze check
verified its generative tensors. Predictive R2 uses the training mean as baseline.
"""
if cuda["tested"]:
    page += f'CPU/CUDA held-out latent similarity: {cuda["heldoutSimilarityCPU"]:.5f}.\n'
page += f"""
Raw [benchmark]({relative}/benchmark/benchmark.json), known-latent fixture,
fitted models and per-backend diagnostics are retained in the run folder.
CPU peak memory was not measured; GPU peak allocation is retained in CUDA
metadata. No upstream MEX was used: the verified frequency implementation
does not call invChol_mex. Optional time-domain MEX compilation is untested.

## Interpretation and remaining limits

Passing integration checks does not establish biological validity or
convergence. Per-backend budgets, objective histories and fit acceptance
remain in the saved diagnostics. Historical bGPFA completion was unassessed.
Corrected drivers require explicit numerical stability. Rejected
fits do not become accepted analysis fits because their trajectories look
plausible. Strict attachment gates remain in force. bGPFA infers unseen and
masked-unit trials by optimizing only the test latent posterior with its fitted
parameters frozen; identical training counts replay the stored posterior. Held-out
scores are comparable only within one backend, and latents inferred from all test
units are reconstruction, not predictive validation. Existing classical
CV/causal contracts and Bayesian covariance-metric restrictions are retained.

Counts and coverage above come from this run's checksummed artifacts. Older
records do not establish coverage for changed code or environments. No new
scientific endpoint or R03 result is introduced.
"""
(base / "README.md").write_text(page, encoding="utf-8")
print("Generated validation page from verified artifacts:", relative)

