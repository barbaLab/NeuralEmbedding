# Scientific Software Development: Documentation, Decision Records, and Reproducibility Specification

**Document ID:** SSD-SPEC-001  
**Version:** 1.0  
**Status:** Proposed repository standard  
**Scope:** Research software, numerical methods, scientific analysis pipelines, simulation frameworks, and scientific libraries  
**Maintainer:** To be assigned by each adopting project  
**Last reviewed:** 2026-10-27

> **Purpose.** Make scientific software understandable, testable, maintainable, and scientifically auditable without making documentation an administrative burden. At any time, a new researcher should be able to determine (1) why the software exists, (2) what scientific claims it can and cannot support, (3) how it works, (4) how its results were validated, (5) what changed and why, and (6) how to reproduce a specified result.

This is a **recommended project policy**, synthesized from established research-software practices. It is not itself a formal community standard. Adapt the required depth to the project's risk, maturity, team size, and publication role.

## 0. Terms and operating principles

- **MUST** = required for compliance with this adopted project policy.
- **SHOULD** = expected unless an explicit, recorded reason justifies an exception.
- **MAY** = optional, appropriate when it provides value.
- **Source of truth** = the one maintained location for a fact or decision; other documents link to it rather than copy it.
- **Scientific validation** = evidence that an implementation and its measurements answer the intended scientific question under stated assumptions. It is **not** synonymous with passing software tests.
- **Software verification** = evidence that the implementation conforms to its specification, such as tests, invariants, and reference comparisons.
- **Run record** = an immutable record of one computational experiment, including inputs, code, configuration, environment, and output identities.

**Operating rules**

1. **Science first.** A feature begins with a scientific or user need, not with an algorithm that happens to be available.
2. **Documentation as code.** Maintain Markdown, diagrams, schemas, examples, and decisions in version control near the implementation. Review them in the same pull request (PR) as relevant code changes.
3. **One fact, one owner.** Avoid competing descriptions of the current method, architecture, benchmark, or validated result.
4. **Write for real readers.** Separate user guidance, API reference, scientific rationale, and developer architecture; do not make one giant undifferentiated README.
5. **Automate what is objectively checkable.** Do not replace scientific peer review with a green CI status.
6. **Record changes of mind.** Preserve the reasons for major decisions, failed approaches, negative results, and superseded analyses.
7. **Scale documentation to risk.** A two-function utility needs far less paperwork than a latent-variable method underpinning a published scientific claim.

---

## 1. The documentation system: what belongs where

| Record | Primary question | Source of truth | Update trigger |
|---|---|---|---|
| Scientific mission and boundaries | Why does the project exist? | `docs/science/vision.md` | Research aims or scope change |
| Scientific questions and claim register | What are we testing, and what is the evidence? | `docs/science/questions.md` | New hypothesis, evidence, or claim revision |
| Methods and measurement specifications | What exactly is computed and assumed? | `docs/methods/` | Algorithm, metric, validation, or estimand changes |
| Roadmap | What is intended next, and why? | `docs/project/roadmap.md` | Milestone or priority changes |
| Current architecture | How are components and data connected? | `docs/architecture/` | Material interface, boundary, or data-flow changes |
| Architectural/major method decisions | Why was option A chosen over B? | `docs/decisions/ADR-*.md` | Nontrivial technical or methodological decision |
| Work and defect tracking | What is in progress, blocked, or complete? | Issue tracker linked to PRs | Work-state changes |
| Computational experiments | What was run, where, and with what result? | Structured run manifests + artifact store | Every substantive run |
| Performance evidence | How fast, scalable, and resource-efficient is it? | `benchmarks/` + versioned reports | Performance-critical changes or release |
| User guidance | How do I install and use the software? | `README.md`, `docs/tutorials/`, `docs/how-to/` | User-facing behavior changes |
| API/data reference | What are the exact interfaces and contracts? | Source docstrings, schemas, `docs/reference/` | Public API or data format changes |
| Release record | What exactly is shipped and compatible? | Tagged release, `CHANGELOG.md`, release manifest | Each release |

**Do not** use a free-form laboratory diary as the sole record for computational results. A narrative research log is useful for observations and ideas, but reproducibility requires structured run metadata. Conversely, the issue tracker should not become the canonical scientific methods document.

### 1.1 The four kinds of user-facing documentation

Organize user-facing material using the Diataxis distinction:

- **Tutorials:** guided learning with a small working example.
- **How-to guides:** steps to perform a particular task.
- **Reference:** exact APIs, parameters, types, units, error behavior, and formats.
- **Explanation:** concepts, rationale, assumptions, limitations, and trade-offs.

Scientific methods often need a dedicated `docs/methods/` area because scientific validity and inferential scope extend beyond ordinary API documentation. Link it from the explanation section; do not duplicate it.

---

## 2. Capture scientific direction before coding

### 2.1 Vision and long-term objectives (`docs/science/vision.md`)

MUST state:

- Scientific problem and why existing approaches are inadequate.
- Intended users, datasets, experiments, and operating settings.
- Short-term deliverables, medium-term capabilities, long-term research aims.
- Explicit non-goals and limits of current evidence.
- Expected scientific contribution versus software-engineering contribution.
- Main risks to scientific validity, reproducibility, security, and sustainability.
- Success criteria that can be evaluated rather than subjective descriptions such as "robust" or "state of the art".

A **vision is not a results section**. Label hypotheses, aspirations, and proposed capabilities as such.

### 2.2 Scientific questions register (`docs/science/questions.md`)

Each important question MUST have a stable ID (for example, `SQ-003`) and:

1. Biological/physical/computational question and motivation.
2. Testable hypothesis and plausible alternatives.
3. Intended observation, estimand, target population, and unit of inference.
4. Input requirements and selection/exclusion criteria.
5. Primary measurement and planned contrasts/evaluations.
6. Validation and falsification conditions, including negative controls where feasible.
7. Status: `proposed`, `in development`, `validated`, `inconclusive`, `refuted`, or `superseded`.
8. Links to method specs, implementation, tests, experiment/run IDs, and authoritative output.
9. Claim boundary: observation, association, prediction, or causal evidence.

**Rule:** A compelling exploratory result does not silently become a prespecified primary analysis. Record when hypotheses and endpoints were chosen relative to data inspection.

### 2.3 Roadmap (`docs/project/roadmap.md`)

Organize roadmap entries by **scientific capability**, not merely by classes or files. Each milestone SHOULD specify:

- Scientific question or user outcome served.
- Deliverable(s) and dependencies.
- Validation/acceptance evidence required to call it complete.
- Owner, status, risks, and explicit decision gate.
- What will be deferred if validation fails.

Distinguish **committed near-term work** from **candidate future research**. Keep current work in issues; do not manually mirror every task in the roadmap.

---

## 3. Document scientific methods as executable contracts

Every consequential algorithm or reported metric MUST have a named method specification, e.g., `docs/methods/trajectory_reliability.md`.

### 3.1 Minimum method record

| Required field | What to record |
|---|---|
| ID, name, version, status | Stable identifier; `proposed`, `experimental`, `validated for [scope]`, `deprecated` |
| Scientific purpose | Question answered and why this method is suitable |
| Mathematical definition | Equations, objectives, optimizers, estimators, loss/scoring functions |
| Inputs and outputs | Data shape, axes, units, coordinate frames, indexing, missingness, allowed ranges |
| Assumptions | Statistical, numerical, mechanistic, and sampling assumptions |
| Data population | Inclusion/exclusion, grouping, experimental/biological replicate, repeated measures |
| Preprocessing | Filtering, scaling, alignment, smoothing, fitting scope, training/test separation |
| Configuration | Defaults, meaningful parameters, initialization, seeds, tolerances |
| Validation | Synthetic cases, reference implementations, held-out performance, null models |
| Failure modes | Non-identifiability, non-convergence, leakage, unstable estimates, invalid inputs |
| Interpretation | Which claims are justified; which are not; uncertainty and caveats |
| Provenance | Code entry points, tests, benchmark reports, run IDs, reference literature |

For stochastic and numerical methods, state the **meaning of a valid result**: convergence criteria, stability thresholds, acceptable numerical tolerances, handling of invalid fits, and any bias introduced by selecting only successful fits.

### 3.2 Scientific validity is a separate gate

A method MAY pass unit tests yet fail scientific validation. For example, a latent dimension estimator can return valid numbers while systematically selecting low dimension because high-dimensional candidates fail to converge.

Require a validation matrix where appropriate:

| Dimension | Evidence to seek |
|---|---|
| Correct implementation | Analytic tests, invariants, reference comparisons |
| Correct target | Synthetic data with known ground truth and expected positive/negative behavior |
| Sampling validity | Independence, hierarchical clustering, balanced/matched samples or explicit sensitivity |
| Generalization | Leakage-safe train/test partition appropriate to the scientific claim |
| Numerical reliability | Convergence, conditioning, optimizer restarts, finite outputs, sensitivity to tolerances |
| Robustness | Reasonable preprocessing, normalization, model, and sample-size alternatives |
| Interpretability | Units, direction, scale, and whether a change means degradation or merely difference |

If an algorithm is useful but not fully validated, publish its limitation in the documentation and expose the status in any user-facing result summary. Avoid global labels such as "scientifically validated" without specifying **for what data, estimand, and operating regime**.

### 3.3 Scientific and technical versioning

Track separately where justified:

- **Software version:** implementation and API changes.
- **Method version:** changes in mathematical definition, default metric, selection rule, or scientific interpretation.
- **Dataset/analysis version:** included observations, preprocessing, and inferential specification.

A bug fix that changes scientific output MUST trigger a validation review, regardless of whether the public API changed.

---

## 4. Architecture and interaction maps

MUST maintain a small, readable architecture map explaining the system as it actually exists. Diagrams SHOULD be text-based and versioned (Mermaid, PlantUML, Structurizr DSL, or equivalent) so changes can be reviewed. They are **documentation**, not evidence that the depicted architecture has been implemented or tested.

### 4.1 Minimum useful diagram set

1. **System context:** researchers, datasets, storage, external libraries/services, and software boundary.
2. **Major components:** acquisition/import, preprocessing, algorithms, metrics, evaluation, persistence, and reporting; specify interfaces and data ownership.
3. **Data/provenance flow:** input -> transformations -> fitted objects -> numerical outputs -> figures/publications; distinguish source data from derivatives.
4. **Dynamic interaction diagram:** use a sequence/flow diagram for one difficult workflow (e.g., cross-validation, scheduler job, parallel map/reduce, checkpoint/restart).

Use the **C4 approach** selectively: system context and container/component views usually suffice. Class-by-class diagrams are optional and should not be produced automatically without a specific reader need. Add deployment/HPC/GPU topology if it materially affects behavior or performance.

For each diagram, annotate: component responsibility; input/output contract; relevant data format/schema; synchronous/asynchronous boundary; state ownership; external dependency; significant failure/retry path. Link diagrams to method specifications and public APIs.

### 4.2 Interface documentation

For every public or cross-component interface, MUST document:

- Parameter and return types, shapes, units, defaults, optionality, error cases.
- Data ordering/alignment assumptions; index/ID semantics and missing values.
- Mutation/side effects, ownership, serialization compatibility.
- Numerical determinism and reproducibility guarantees, if any.
- A tested minimal example.

Prefer generated API pages from typed code/docstrings, with manually maintained conceptual explanations. Do not manually maintain the same parameter list in three locations.

---

## 5. Computational complexity, performance, and scalability

**Document complexity and measure performance. They answer different questions.** Big-O characterizes how work grows with input size, but cannot establish practical performance, memory demand, or GPU benefit.

### 5.1 Per-algorithm complexity contract

Performance-critical algorithms SHOULD report:

- Defined size variables (for example, `N` = units, `T` = time points, `K` = trials, `d` = latent dimensions).
- Expected time complexity and peak space complexity, with assumptions.
- The dominant operations (linear algebra, optimization iterations, I/O, serialization).
- Whether complexity refers to training, inference, metric computation, or full pipeline.
- Relevant data-layout and precision choices (sparse/dense, float32/float64, GPU memory).
- Known scalability limits and degeneration/failure cases.

If an exact complexity bound is uncertain, say so and provide a reasoned empirical scaling estimate instead. Avoid unsubstantiated complexity claims for iterative optimizers whose iteration count depends on conditioning and convergence.

### 5.2 Reproducible benchmark record

Every benchmark used to justify performance SHOULD capture:

- Benchmark ID, purpose, exact code commit and comparison baseline.
- Dataset type, generator/checksum, input dimensions and realistic workload.
- Hardware: CPU model, cores, RAM, GPU model/VRAM, storage, accelerator topology if relevant.
- OS, compiler/interpreter, dependency versions, BLAS/CUDA/runtime versions as relevant.
- Threads, workers, processes, precision, scheduler limits, affinity, and configuration.
- Warm-up, measurement method, repetitions, aggregation and variation.
- Wall time, throughput, peak RAM, peak VRAM, and relevant I/O/runtime breakdown.
- Scientific/numerical equivalence checks against the reference implementation.
- Scaling curves (input size, workers/cores/GPUs) when parallelism is claimed.

For parallel systems distinguish:

- **Strong scaling:** fixed total workload, increasing compute resources.
- **Weak scaling:** workload grows with resources, measuring time/resource behavior.
- **Efficiency:** e.g., observed speedup divided by number of resources; specify baseline and accounting.
- **End-to-end vs kernel timing:** do not omit loading, communication, synchronization, and serialization when claiming user-visible speedups.

Benchmark scripts SHOULD be versioned and runnable without a hidden manual setup. Do not combine timings from different machines as if they were matched comparisons. A faster implementation MUST NOT be accepted solely on speed if it changes the scientific estimand or produces unacceptable numerical discrepancies.

### 5.3 Optimization workflow

1. Define meaningful performance and correctness targets.
2. Establish a repeatable baseline.
3. Profile to identify actual bottlenecks (CPU, memory, I/O, parallel overhead).
4. Implement one attributable change.
5. Re-run scientific equivalence and regression tests.
6. Repeat matched benchmarks; report effect size and variability.
7. Record the decision and trade-offs, including added complexity or memory use.

Performance regression thresholds SHOULD be set on stable benchmark environments. Treat noisy timing signals as review prompts, not unconditional CI failures.

---

## 6. Tests, validation, and continuous integration

The test strategy MUST reflect scientific risk, not merely code coverage.

| Layer | Primary purpose | Examples |
|---|---|---|
| Unit | Local behavior and invariants | Shapes, units, edge cases, numerical identities |
| Property/metamorphic | Behavior under controlled transformations | Permutation invariance, scaling response, monotonicity where expected |
| Integration | Component contracts | Reader -> preprocessing -> fit -> metrics -> export |
| Regression | Detect unintended output changes | Frozen small fixtures, tolerated numeric differences |
| Synthetic scientific validation | Check scientific meaning | Known latent rank, timing jitter, rate-only change, rotation, null effects |
| Held-out/benchmark validation | Generalization and operating regime | Leakage-safe folds, matched input sizes, performance scaling |
| Reproduction smoke test | Regenerate a published/canonical example | Clean environment -> expected checked outputs |

**Minimum CI gates:** installation/build, lint or equivalent static checks, fast tests, documentation build/link or example checks, schema validation, and a small end-to-end run. More expensive scientific validation and benchmarks MAY run nightly, before a release, or on explicit request; release notes must state which gates were run.

For scientific tests:

- Control random seeds **and** record the limits of determinism across hardware/backends.
- Use numerical tolerances justified by floating-point behavior; avoid universal bitwise equality.
- Verify train/test separation at the correct grouping level for the claim.
- Test invalid inputs and failure handling, not just successful outputs.
- Detect silent non-convergence, NaNs, inappropriate data leakage, and truncated outputs.
- Include scientifically plausible negative controls; do not only test cases engineered to succeed.
- Keep slow benchmark and validation suites separate from fast developer feedback.

A green CI badge means specified checks passed. It **does not certify** that every scientific claim is correct.

---

## 7. Reproducible experiments, provenance, and data stewardship

### 7.1 Data and analysis lineage

MUST make the analytical chain reconstructable:

`raw/controlled input -> preprocessing -> analysis-ready dataset -> method/configuration -> fitted object -> metric/estimate -> locked output -> figure/report`

- Treat original/raw data as immutable. Never overwrite original measurements in place.
- Use identifiers and manifests for samples, sessions, units, trials, observations, and exclusions as appropriate to the discipline.
- Record data licensing, permissions, privacy restrictions, access procedures, and retention policy.
- Keep large/sensitive data in an appropriate managed store, not automatically in Git.
- Define schemas, units, missing-data codes, quality-control decisions, and dataset versions.
- Keep outputs labelled **exploratory**, **validated**, **locked for publication**, or **superseded**.
- Generate final graphics from frozen numerical/source-data artifacts rather than silently refitting models in plotting code.

### 7.2 Minimal machine-readable run manifest

Every substantive computational result MUST be associated with a run manifest (JSON/YAML or an experiment-tracking record) containing:

```yaml
run_id: "2026-10-27T160000Z-example"
status: "exploratory"   # exploratory | validated | locked | superseded | failed
scientific_question_id: "SQ-003"
method_id: "METHOD-002"
method_version: "1.1"
code_commit: "<full commit hash>"
software_version: "<release or development version>"
input_dataset_ids: ["<dataset id/version/hash>"]
config_file: "configs/example.yaml"
config_hash: "<sha256>"
seed: 12345
environment_lock: "<path or artifact id>"
hardware_profile: "<path or profile id>"
split_manifest: "<path or null>"
started_utc: "<ISO-8601 timestamp>"
completed_utc: "<ISO-8601 timestamp>"
outputs:
  - artifact: "<path or content-addressed URI>"
    sha256: "<hash>"
validation_report: "<path>"
notes: "<link to issue or experiment note>"
```

This is an **illustrative project schema**, not an existing external standard. A project MUST define which fields are required for each run type; prohibit hand-edited hashes; and distinguish an execution that completed successfully from a scientifically valid output.

For publication-critical outputs, freeze code, inputs, configuration, environment specification, diagnostics, model artifacts (when relevant), machine-readable result tables, figures, and a reconstruction command. Verify a fresh rerun under an independently prepared environment when practical. Exact floating-point identity is not always realistic across GPU/BLAS/compiler stacks; document expected tolerances and numerical nondeterminism.

### 7.3 Lab notes versus run records

Use lightweight dated research notes for interpretation, unexpected results, design sketches, and prospective ideas. Link these notes to `run_id`, issue, and decision IDs. Do not manually transcribe hundreds of result values into notes or use discussion threads as the only record of a methodological decision.

---

## 8. Decisions, issues, and change bookkeeping

### 8.1 Architecture and methodology decision records (ADRs)

Create an ADR for decisions with persistent consequences: algorithm selection, major API boundary, storage format, splitting strategy, precision policy, parallelization approach, scientific endpoint definition, or change in validation requirements.

An ADR MUST state: **context/problem; alternatives; decision and rationale; scientific/technical consequences; status; date; owner; links to supporting evidence.**

Use statuses such as `proposed`, `accepted`, `rejected`, `superseded`. An accepted ADR SHOULD remain as history; a subsequent ADR supersedes it, with cross-links. Avoid rewriting past rationale to make an old decision appear prophetic.

### 8.2 Issues and PRs

An issue SHOULD contain objective, motivation, acceptance criteria, risks, and relevant IDs. A PR SHOULD link the issue and describe actual behavior change, scientific implications, tests, docs, compatibility, and performance impact.

**One issue does not need one ADR.** Ordinary bug fixes belong in issues/PRs; decisions that will be important to understand months later belong in ADRs.

### 8.3 Scientific claim and result status

For claims used in reports/papers, maintain stable identifiers and explicit pointers to authoritative outputs. MUST record when an analysis is superseded and why. Never resolve contradictions by selecting the more favorable result. An unvalidated exploratory result MUST NOT be described as a locked scientific finding.

---

## 9. Required documentation updates during development

**Definition of done:** Code is not complete if the change leaves important documentation inaccurate.

| Change class | Documentation/tests normally updated in same PR |
|---|---|
| New user-visible feature | Tutorial/how-to or usage example, API docs, integration test |
| Public API or schema change | Generated reference/source docstrings, compatibility notes, examples/tests |
| Numerical method/metric change | Method specification, scientific validation, regression tests, method version, impacted claims |
| Data/preprocessing change | Data schema/manifest, pipeline diagram, sample counts, validation evidence |
| Major architecture change | Component/data-flow diagram, ADR, deployment/interaction details |
| Performance optimization | Complexity notes if changed, benchmark comparison, numerical-equivalence test |
| Bug fix changing scientific output | Reproduction note, affected outputs, downstream invalidation, changelog, scientific review |
| Dependency/runtime change | Lockfile/container/environment record, compatibility tests, relevant benchmarks |
| Release | Version, changelog, citation metadata, validated capability summary, archive/DOI if relevant |

**PR review checklist** (copy into the repository's PR template):

```markdown
- [ ] Scientific/user objective and scope are stated; linked issue/question IDs.
- [ ] Implementation and affected API/data contracts are documented.
- [ ] Method and scientific assumptions were reviewed if outputs could change.
- [ ] Tests, synthetic controls, and numeric comparisons are adequate for risk.
- [ ] Architecture/flow and ADR updated if applicable (or N/A justified).
- [ ] Computational complexity/benchmark updated if performance-relevant.
- [ ] Run/config/seed/provenance are recorded where results are reported.
- [ ] Existing documentation, examples, and release notes remain accurate.
- [ ] Downstream outputs or scientific claims requiring revalidation are identified.
```

### 9.1 Maintenance cadence

- **Each PR:** affected docs/tests/diagrams alongside code.
- **Each milestone:** review scientific objective, evidence, open contradictions, and roadmap gate.
- **Each release:** check installation, example reproduction, method compatibility, citation/release metadata, and unresolved limitations.
- **Before a paper or archived research release:** clean-room reproduction and explicit result/claim sign-off.
- **Periodically (for an active multi-person project):** owner audits broken links, stale diagrams, deprecated methods, untriaged issues, unsupported dependencies, and restoration of archived artifacts.

Use a scheduled review only where the project is long-lived or has substantial turnover; small research scripts do not need process-heavy ceremonies.

---

## 10. Repository layout (illustrative, not mandatory)

```text
project/
  README.md                  # What, who for, minimal quick start, navigation
  LICENSE
  CITATION.cff               # If released/citable
  CHANGELOG.md
  CONTRIBUTING.md
  pyproject.toml             # Or corresponding build/project manifest
  environment.lock           # Or ecosystem-specific lock specification
  src/
  tests/
    unit/
    integration/
    scientific/
    fixtures/
  docs/
    index.md
    tutorials/
    how-to/
    reference/
    explanation/
    science/
      vision.md
      questions.md
    methods/
    architecture/
      context.md
      components.md
      data_lineage.md
      workflow.md
    decisions/
      ADR-0001-example.md
    project/
      roadmap.md
    releases/
  schemas/
  configs/
  scripts/
  benchmarks/
    README.md
    run_benchmarks.*
    results/
  experiments/
    README.md                 # Registry/index, not huge raw outputs
  .github/workflows/         # Or equivalent CI platform
```

**Data storage policy:** Large data, model checkpoints, run archives, and publication snapshots MAY be external (object storage, institutional repository, data-versioning tool, archive) as long as their IDs, checksums, accessibility, and retention are documented. Do not commit confidential data or secrets.

Avoid creating placeholder folders until a concrete need exists. The diagram and directory structure are recommendations, not a mandated technology stack.

---

## 11. Copy-ready record templates

### 11.1 Scientific question

```markdown
# SQ-XXX - <Question>
Status: proposed | in development | validated | inconclusive | refuted | superseded
Owner: <role/person>    Last reviewed: YYYY-MM-DD

## Motivation and hypothesis
## Competing explanations and falsification conditions
## Experimental/data population and unit of inference
## Estimand, measurements, controls and comparison
## Validation and acceptance criteria
## Linked methods, issues, runs and authoritative outputs
## What the evidence currently supports (and does not)
## Next decision gate
```

### 11.2 Method specification

```markdown
# METHOD-XXX - <Method name>
Version: <method version>    Status: experimental | validated for <scope> | deprecated
Scientific question(s): SQ-XXX

## Intended scientific quantity and mathematical definition
## Assumptions and trial/sample population
## Input/output schema: units, dimensions, IDs, missingness
## Preprocessing, fitting, normalization and parameters
## Numerical complexity, convergence and failure behavior
## Training/evaluation separation and leakage safeguards
## Verification and scientific validation evidence
## Limitations, invalid conditions and claim boundaries
## Implementation, API, tests, benchmarks and run references
```

### 11.3 Decision record

```markdown
# ADR-XXXX - <Decision title>
Status: proposed | accepted | rejected | superseded
Date: YYYY-MM-DD    Owner: <role/person>
Related: SQ-XXX, METHOD-XXX, issue/PR links

## Context and decision required
## Options considered (including do nothing)
## Evidence and trade-offs
## Decision and rationale
## Scientific, reproducibility, compatibility and performance consequences
## Validation or reversal conditions
## Supersedes / superseded by
```

### 11.4 Benchmark comparison

```markdown
# BENCH-XXX - <Workload and question>
Code versions / commits: baseline <...>, candidate <...>
Inputs: size, data ID/generator, workload, precision
Hardware/software: CPU/GPU/RAM, OS, runtime, library versions
Execution: threads/workers, warm-up, repeats, timing boundary
Correctness: numerical equivalence metric and tolerance
Results: wall time, throughput, peak memory, variation, scaling
Interpretation: bottleneck, speedup, uncertainty, limitations, decision
Artifacts: command, raw timings, profiler files, run manifest links
```

### 11.5 Claim-to-code traceability table

Maintain a short table or registry with these fields, either within `questions.md` or in a generated index:

| Claim ID | Scientific question | Method version | Code/run artifact | Verification/validation | Current output | Status |
|---|---|---|---|---|---|---|
| CLAIM-001 | SQ-003 | METHOD-002 v1.1 | RUN-0082 | VAL-0021 | results/v1/table.csv | exploratory |

**Example is illustrative**; it does not assert a real scientific result. A claim should not be marked `validated` simply because its code executed without errors.

---

## 12. Adoption levels and practical rollout

A full structure is inappropriate for a one-off script. Choose a documented profile.

| Requirement | Level A: prototype | Level B: shared scientific tool | Level C: publication-critical/platform |
|---|---|---|---|
| README, version control, install/run instructions | MUST | MUST | MUST |
| Scientific question, assumptions, sample/data definition | Brief MUST | MUST | MUST |
| Method definitions and tests | Minimum MUST | MUST | MUST + independent review where feasible |
| Issue/PR history | SHOULD | MUST | MUST |
| Architecture diagram | Optional until complex | SHOULD | MUST for key workflows |
| ADRs for consequential choices | SHOULD | MUST | MUST |
| Run manifests and datasets | For result-bearing runs | MUST | MUST + immutable archives |
| Synthetic/negative scientific controls | When needed for question | MUST for consequential methods | MUST with documented limitations |
| Performance benchmark | If relevant | For critical operations | For claimed speed/scaling and bottlenecks |
| CI and documentation checks | SHOULD | MUST | MUST |
| Citable release metadata and DOI | If published | SHOULD when released | MUST if deposited/citable; respect access constraints |
| Independent clean reproduction | SHOULD | Before major release | MUST before locked scientific publication |

### Recommended initial implementation order

**First PR (essentials):** `README.md`; `science/vision.md`; `science/questions.md`; first method spec; basic tests and CI; issue tracker; a reproducible example with a run record.

**Next milestone:** component/data-flow diagram; first ADR; a scientific synthetic-validation suite; a small benchmark covering the computational bottleneck.

**Before external use/publication:** documented failure limits; frozen input/output provenance; clean environment rerun; release and citation metadata; independent review of claims, numerical equivalence and sample accounting.

**Anti-patterns to avoid:** large speculative design documents never updated; copied parameter lists; diagram collections with no readers; opaque notebooks as the only executable pipeline; recording only successful experiments; a test-suite green check treated as scientific validation; performance comparisons with differing workloads; treating a new algorithm or smaller P-value as automatically more scientifically meaningful.

---

## 13. Source standards and methodological references

The following sources informed this project-specific specification. They supply **guidance**, not a mandatory universal template. The `MUST`/`SHOULD` requirements above are the proposed local policy.

1. **FAIR Principles for Research Software (FAIR4RS):** findability, accessibility, interoperability, reuse, provenance, identification and software metadata. https://www.nature.com/articles/s41597-022-01710-x ; https://www.rd-alliance.org/groups/fair-research-software-fair4rs-wg/outputs/fair-principles-for-research-software-fair4rs-principles-2/
2. **The Turing Way:** reproducible research, version control, computational environments, documentation and project design. https://book.the-turing-way.org/
3. **Institute for Research Software / Software Sustainability Institute:** research-software documentation, testing, management plans, sharing and sustainability. https://www.software.ac.uk/blog/what-are-best-practices-research-software-documentation ; https://www.software.ac.uk/guide/writing-and-using-software-management-plan ; https://www.software.ac.uk/guide/testing-your-software
4. **Diataxis:** tutorials, how-to guides, reference, explanation. https://diataxis.fr/
5. **C4 model:** hierarchical architecture diagrams, interactions, deployment views. https://c4model.com/
6. **Architectural decision records:** why decisions were made, consequences and supersession. https://gds-way.digital.cabinet-office.gov.uk/standards/architecture-decisions.html ; https://martinfowler.com/bliki/ArchitectureDecisionRecord.html
7. **FORCE11 Software Citation Principles and developer checklist:** attribution, version-specific identification, citable releases. https://force11.org/info/software-citation-principles-published-2016/ ; https://github.com/force11/force11-sciwg/blob/master/guidance/software_citation_checklist_for_developers.md
8. **CodeMeta and RO-Crate:** machine-readable software metadata and research-object packaging/provenance. https://codemeta.github.io/ ; https://www.researchobject.org/ro-crate/specification.html
9. **Research software testing and documentation (2025):** research-specific CI, testing and documentation workflows. https://eceasst.org/index.php/eceasst/article/view/2622
10. **Reproducible Builds (definition):** precise distinction between reproducible computational experiments and bit-for-bit reproducible software builds. https://reproducible-builds.org/docs/definition/

### Scope note

This specification primarily governs **research software development and scientific computation**. Regulatory validation (clinical/medical devices, safety-critical control, human-subject data systems, security-certified software) may require additional formal quality, risk, privacy, and change-control processes. Do not assume adherence to this document establishes regulatory compliance.
