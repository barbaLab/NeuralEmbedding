# Data, coordinate and output contracts

[API map](api-overview.md) · [Methods](../methods/index.md)

| Boundary | Shape/meaning | Identity, units and invalidity |
|---|---|---|
| Count reader / functional fit | Numeric units × bins, units × bins × trials, or vector of trial cells; unequal lengths allowed | Finite nonnegative integer counts; same unit count/order; at least 2 bins; no pre-transformed rates |
| `datareader.read` record | `counts`, per-trial `time`, `fs`, `sampleWidthMs`, unit/trial/group IDs, area/condition and provenance | Seconds; `fs` agrees with regular time grids; absent time/fs defaults to 1000 Hz and zero origin, explicitly recorded |
| Struct input | Exactly one of `counts` or `data`; scalar record or per-trial struct array | Embedded/explicit metadata conflicts rejected; aliases not guessed |
| Model | `schemaVersion=2`, method/options, masks/IDs, means/scales, loadings/transform, diagnostics and parameters | Raw input unit IDs retained separately from surviving unit IDs; FA/GPFA parameters include C, d, R and GPFA kernel terms |
| Inference | Per-trial `latent`, `nativeLatent`, `prediction`, `posteriorCovariance` | Latent dimension × bins; prediction retained units × bins in transformed-count units; covariance dimension × dimension × bins for FA/GPFA, empty for PCA |
| Metric input | `schemaVersion=1`, trial records with `Z`, `timeSeconds`, `valid`, events/labels | **Time × dimension**; explicit AnimalID, SessionID, Phase, Area, ConditionID, TrialID, coordinates and preprocessing |
| Metric identities | `OriginalTrialID`, `GroupID`, optional Outcome and fit IDs | Defaults from TrialID do not verify acquisition identity or independence; bootstrap copies must retain original identity |
| Metric result | Name/version/schema, value/status/valid, estimates and byTrial/byTime/byUnit/byFold/byResample tables | Counts, support, warnings, normalization, coordinates, fit provenance, seeds and data/config/cache hashes accompany values |
| Export | MAT, long-form CSV, configuration JSON and manifest | Standard JSON `null` for nonfinite values; status remains necessary; new or empty output directory only |
| Task-structure data | TrialManifest, UnitManifest, keyed area/ensemble views and shared split registry | Source population/exclusions preserved; unknown provenance differs from false or evidenced true; no-attempt rows cannot become grasp-aligned selected trials |

Sources: [reader options](../../+datareader/options.m), [reader](../../+datareader/read.m), [input validator](../../+metrics/+internal/validateInput.m), [model preparation](../../+embedding/+internal/prepareFold.m), [inference](../../+embedding/infer.m), [result](../../+metrics/+internal/result.m), [export](../../+metrics/export.m), [task contract](../task_structure.md).

## Coordinates and missingness

The [session-array contract](ne-pipeline.md) adds normalized session values and
count/time `population` signatures to cohort records. Raw source labels remain
distinct from a split registry's analysis groups. Full nested CV, declared score
space and optional descriptive final models are preserved; a flat validation CSV
does not replace them. These additions do not change the existing schema-2
numerical model definition or metric coordinate conventions.

For FA/GPFA the saved transform satisfies `C*x = Corth*xOrth`. Orthogonal observation coordinates retain scale through the transformed state; arbitrary latent rescaling/standardization changes many geometry estimands. Functional inference and the metric adapter transpose explicitly. Never infer orientation from a dimension's size.

Metric validity masks preserve missing rows. Common-grid metrics reject implicit interpolation; physical-time derivatives cannot cross gaps and leave endpoints unavailable. Default `MinCoverage=1` requires complete requested support; a partial diagnostic value is not the primary. Unknown metadata is not evidence of matched units, synchronized recording or independent windows.

## Reproducibility boundary

Model/metric schemas are implementation versions, not scientific validation status. A `CacheKey` supports identity and reuse but is not a complete publication manifest. The scheduler separately hashes source/config/input and verifies output bytes. No general encrypted archive, data-access policy or long-term retention service is supplied. The study owner must specify permissions, dataset IDs, retention, exclusions, uncertainty and biological replicate structure in the [run record](../project/documentation-maintenance.md).
