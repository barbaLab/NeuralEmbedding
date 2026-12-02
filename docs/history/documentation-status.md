# Documentation audit: 2026-10-27

[Documentation home](../index.md) · [Backlog](../project/roadmap.md)

## Audited authority

The active checkout is the repository whose verified Git remote is [barbaLab/NeuralEmbedding](https://github.com/barbaLab/NeuralEmbedding). HEAD was `1e37b8e12c6235c5811b53f69957efe2f8ded04e`; substantial modified/untracked implementation files already existed. The audited executable source revision reported by the library is `07f3e8b683e7f5fe9e6675f37bdab0c5c833f74bcd5f09b16f42508873a0f522`. The [source-file manifest](../validation/audit-2026-10-27/source-files.csv) records file hashes so HEAD is not misrepresented as the complete source identity.

The supplied SSD-SPEC-001 v1.0 was read and adopted gradually at Level C. The R03 scientific charter and current behavioural decision record were consulted for scope/endpoint/inference boundaries; no manuscript numbers or new biological analyses were produced. Existing source material, notes, raw data and unrelated working-tree changes were preserved. No commit, push, merge or publication was performed.

## Fresh verification

- Existing `embedding_workflow`: passed on synthetic counts.
- Functional model MAT round-trip and identical restored inference: passed (PCA).
- Cell collection of fitted class handles, cached trajectories/fit timestamp/metric results: passed.
- Post-load frozen projection and metric recomputation: passed.
- Metric MAT/CSV/JSON export: passed.
- Selected framework, metric-edge-case and NeuralDynamics tests: **46 passed, 0 failed, 0 incomplete**.

Evidence: [summary](../validation/audit-2026-10-27/summary.json), [per-test results](../validation/audit-2026-10-27/test_results.csv), [environment](../validation/audit-2026-10-27/environment.json), [runner](../validation/audit-2026-10-27/verify_workflows.m), [reproduction record](../validation/audit-2026-10-27/run-record.json). The initial restricted MATLAB startup failed; the same bounded synthetic workload ran successfully with normal MATLAB filesystem access. No scientific data were touched.

To reproduce from this complete checkout in MATLAB, with a **new** output directory:

```matlab
repo = pwd;
addpath(fullfile(repo,'docs','validation','audit-2026-10-27'));
verify_workflows(repo,tempname);
```

This is an audit snapshot, not a permanent regression runner. No runtime/performance claim is derived from its test durations.

## Inspected implementation and limitations

The [component inventory](../architecture/components.md) and [method inventory](../methods/index.md) link the reviewed interfaces and major algorithms. The [inspection manifest](../validation/audit-2026-10-27/inspection.md) distinguishes substantive source inspection from file inventory and pre-existing prose. Prior metric/harmonization/optimization records were treated as historical evidence with their own source binding; they were not relabelled as fresh test runs.

Not freshly verified: the full MATLAB suite, real R03 fitting/biological inference, full FA/GPFA convergence and optimization/backend parity, parallel performance, optional GPU/MEX/gramm paths, all visualization/event APIs, every object array shape, other MATLAB/OS versions, remote CI status and clean external installation. Historical private results were not imported or published.

Important findings: archived CCA/MCCA; three disabled registry backends; descriptive versus fully CV metric scopes; full-trial smoothing versus prefix inference; unconverged outer fits retaining diagnostic scores; unresolved R03 trial/group/synchrony provenance; retained object metric history after preprocessing; absent consolidated release/license/citation/environment metadata. These are distinguished as documentation, validation, data or implementation work in the [prioritized backlog](../project/roadmap.md).

## Documentation verification and adoption

The [documentation-check report](../validation/audit-2026-10-27/documentation-checks.json) records file/anchor/navigation checks, Mermaid outcomes and preservation checks performed for this delivery. New files are listed in the [delivery manifest](../validation/audit-2026-10-27/delivered-files.csv). Checks cover this documentation increment; old historical Markdown is preserved and may retain obsolete statements or local paths, called out where encountered.

The initial system supplies populated user guidance, current architecture/method navigation, scientific scope/questions, verification boundaries, complexity/benchmark plan, an ownership ADR, roadmap and linked Obsidian notebook. Level C remains incomplete: release/CI integration, broader independent method review, scientific data gates and publication reconstruction must still be completed for their intended use.
