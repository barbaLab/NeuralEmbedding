# ADR-0002: Separate fitting, inference and metric epochs

Date: 2026-10-29. Status: implemented for exploratory use under the user's pipeline-extension request; scientific endpoint approval is separate. Owner: repository maintainer; acceptance of final scientific settings remains pending.

The R03 audit found outcome-confounded blocked folds and rank-dependent GPFA failures. The requested workflow requires outcome-aware independent groups, PM/S1/ALLneurons and restricted fitting with complete-trial inference.

Decision: extend the existing split registry with an explicit strict outcome mode; reuse nested CV, fitted model transforms, method-specific inference and registered trajectory metrics. A general epoch coordinator handles masks and provenance. Private R03 helpers map study data without embedding study assumptions in algorithms. Primary populations retain all QC units; repeated count matching is separate. Preserve old APIs and numerical outputs.

Alternatives rejected: refitting full-trial preprocessing, naive FA/GPFA loading projection, forcing outcome balance by removal/duplication, pretending saved row order is chronology, or treating pooled structure as communication. Silently using the old permissive stratifier would not guarantee mixed-outcome evaluation.

Consequences: rare classes can require reduced folds or explicit fallback; inner validation can remain unsupported. Missing timing/synchrony may leave combinations unavailable. Pre-smoothing is rejected until boundary semantics are validated. Source identities change. GPFA timescale identification remains an empirical sensitivity requirement. Revisit if provenance, posterior-reference tests, scientific controls or trial matching fail. The original documentation-ownership decision and historical run records remain intact.
