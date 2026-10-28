# NeuralEmbedding documentation

NeuralEmbedding is a MATLAB library for count-based PCA, FA and GPFA, held-out neural prediction, and explicitly defined population/trajectory measurements. Start with the [verified synthetic tutorial](tutorials/first-embedding.md). Biological validity depends on the data, sampling and scientific question; a successful computation does not establish it.

This documentation describes the **local working tree audited on 2026-10-27**, based on commit `1e37b8e12c6235c5811b53f69957efe2f8ded04e` plus pre-existing changes. Some implementation files were untracked. A fresh checkout of that commit alone is not this software snapshot. See [audit and verification status](project/documentation-status.md).

## Find what you need

| Need | Start here |
|---|---|
| Install and run a first analysis | [First embedding](tutorials/first-embedding.md) |
| Select data, fit, infer and compute metrics | [Working with embeddings](how-to/working-with-embeddings.md) |
| Save and restore objects/models | [Saving and loading](how-to/saving-and-loading.md) |
| Find interfaces, formats or options | [API map](reference/api-overview.md), [data contracts](reference/data-formats.md), [configuration](reference/configuration.md) |
| Understand what the measurements mean | [Scientific concepts](explanation/scientific-concepts.md), [method inventory](methods/index.md) |
| Understand the implementation | [Architecture](architecture/overview.md), [components](architecture/components.md), [data flow](architecture/data-flow.md), [object lifecycle](architecture/object-lifecycle.md) |
| Evaluate evidence and limitations | [Verification strategy](validation/test-strategy.md), [scientific validation](validation/scientific-validation.md) |
| Investigate speed or memory | [Complexity](performance/complexity.md), [benchmarking](performance/benchmarking.md) |
| Plan or maintain development | [Vision](science/vision.md), [questions](science/questions.md), [roadmap](project/roadmap.md), [maintenance](project/documentation-maintenance.md), [decisions](decisions/index.md) |

## Evidence vocabulary

- **Verified in this audit:** named synthetic examples/assertions or selected tests actually executed against the recorded snapshot. The evidence and exclusions are in the [audit record](project/documentation-status.md).
- **Implemented, not rerun here:** inspected source and, where available, older test records; no fresh blanket validation claim.
- **Documented, unverified:** a previous statement that needs source/runtime confirmation.
- **Proposed:** future work or an audit recommendation, not an implemented capability or approved research endpoint.
- **Archived/disabled:** historical code under `deprecated/`, or a registry entry returning `notImplemented`.

The current registry contains **15 names: 12 implemented and 3 disabled**. `taskReliability` bypasses latent fitting; CCA/MCCA are archived. Older references to “ten metrics” describe an earlier increment. The [inventory](methods/index.md) is the current navigation authority; numerical defaults remain in source.

## Existing detailed documentation

The [metric contracts](metrics/README.md), [task-structure contract](task_structure.md), [multiset boundary](../MULTISET_STATUS.md), [customization guide](../CUSTOMIZATION.md), and [count-model contract](../VALIDATION.md) remain useful. The [implementation map](neuraldynamics_implementation_map.md) is a historical development snapshot: its early `r03_full` proposal is not a supported profile. The current task-structure contract explicitly excludes it.

This is portable Markdown for GitHub; it is not a GitHub Wiki or a deployed documentation site. Level C adoption is gradual and incomplete. [Policy and ownership](project/documentation-maintenance.md) explain how the repository and Obsidian workspace stay consistent.
