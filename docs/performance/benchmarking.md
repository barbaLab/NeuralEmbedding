# Benchmark evidence and reproducible plan

[Complexity](complexity.md) · [Roadmap](../project/roadmap.md)

No new performance benchmark was executed in the 2026-10-27 documentation pass. Test durations are verification metadata, not speed benchmarks. No GPU scaling, full-cohort speedup or measured peak worker memory is established here.

## Existing evidence inspected

- The repository contains [run_baseline](../../benchmarks/run_baseline.m), [syntheticFixture](../../benchmarks/syntheticFixture.m), [run_scaling](../../benchmarks/run_scaling.m), [run_kernel_benchmarks](../../benchmarks/run_kernel_benchmarks.m), [benchmark_metrics](../../examples/benchmark_metrics.m), and [performance_workflow](../../examples/performance_workflow.m).
- [Historical metric evidence](../metrics/IMPLEMENTATION.md) and [verification metadata](../metrics/validation/verification_record.json) record prior benchmark/characterization artifacts. Their source revisions differ from the current task's source identity. They are not newly executed measurements.
- A local optimization handoff report outside the repository was inspected; it reports fixed-workload CPU comparisons and explicitly missing worker/kernel memory peaks. Its large private fixtures/results are not imported here. Numeric speedups are deliberately not promoted to current release guarantees without binding and reviewing those artifacts.
- The kernel benchmark constructs some GPFA-shaped parameter fixtures from FA fits for prediction timing. That workload is a kernel/parity test, not a fitted full GPFA cohort performance study. It records one warmup, three timing repetitions, fixture hashes/environment, and labels peak memory unmeasured.

## Proposed next benchmark

Start with a new output directory and the documented public [performance_workflow](../../examples/performance_workflow.m) or [benchmark function](../../+performance/benchmark.m); inspect their accepted fixture/configuration before running. No fictitious benchmark wrapper is introduced by this documentation.

1. State the scientific workload: U, R, all trial lengths, q/rank grid, transform/bin width, folds, starts, iteration budgets, targets and support. Freeze generator/input hashes and split IDs. Preserve numerical failures in both arms.
2. Record exact source hashes/commit plus dirty state, MATLAB/toolboxes/BLAS/platform, CPU/RAM, storage, optional MEX identity, worker count, thread policy and seeds.
3. Compare reference and one explicit candidate on identical data. Warm both; repeat at least the runner's documented repetitions. Separately time cold startup, fitting, prediction, metric computation, hashing/serialization and end-to-end execution.
4. Require structural equality of IDs/masks/folds/statuses and scientifically justified numerical tolerances before interpreting speed. Use [compareResults](../../+performance/compareResults.m); inspect discrepancies, not only its pass flag.
5. Save raw repeated timings and variation, numerical comparison, environment, configuration and reconstruction command. Measure peak process/worker RAM explicitly or keep it labelled unmeasured; do not substitute [estimateMemory](../../+performance/estimateMemory.m).
6. For scaling, distinguish fixed-workload strong scaling from workload-per-worker weak scaling. Include communication, filesystem contention and failure/resource limits. Do not extrapolate a synthetic kernel result to real cohort throughput.

Gate: a backend-default proposal needs representative performance plus parity evidence, a compatibility review and an ADR. A faster execution with a changed estimand is not an acceptable optimization result.
