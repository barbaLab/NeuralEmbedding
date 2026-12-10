# MATLAB programming and commenting specification

Version 1.0 · 28 October 2026

Use this file to instruct a coding agent writing, changing, or documenting MATLAB code in the author's style. It is self-contained: the original style-reference folder and the companion review notes are not required to apply it.

**Aim:** write compact, readable scientific MATLAB that fits the surrounding code. Preserve familiar domain notation, make data meaning explicit, and explain decisions in plain language. Correctness, scientific meaning, and the user's requested scope take priority over cosmetic consistency.

This specification combines recurring patterns inspected in `C:\Users\fedba\Documents\MATLAB` with selected MATLAB community guidance and current MathWorks documentation. **The NeuralEmbedding repository was excluded as a style source.** The separate `NeuralEmbedding scripts` folder was also omitted from this review. Calls to NeuralEmbedding in other scripts were treated only as surrounding script text; its implementation was not inspected. Folder location does not establish authorship. Shared libraries and copied examples do not define the author's personal voice.

## 1. Apply the right scope

**Must** means a requirement; **should** means a default that can yield to a clear local reason. Apply explicit user instructions and applicable project instructions first. Preserve external contracts. Within those limits, match a coherent existing file before applying these defaults to new code. Do not reproduce a defect just because it is local practice.

| Task | Agent behaviour |
| --- | --- |
| Write new code or implement a requested change | Apply the naming, documentation, design, and verification guidance below. Make the functional changes needed for the request. |
| Improve readability or comments | Preserve behaviour. Improve prose, help text, section titles, and safe layout. Rename only clearly local names after checking their complete scope. Report suspected defects separately. |
| Refactor | Preserve the agreed interface and behaviour; check affected callers and numerical results. A style request alone does not authorize a structural rewrite. |

Before editing, establish the target files, supported MATLAB release, relevant dependencies, and existing test conventions from available project material. Do useful work with the information available; ask only when a missing decision materially affects correctness or scope. Reference folders are not editing targets unless the user says so.

Do not modify vendored code, attribution, licence text, generated files, or read-only references as a style exercise. Keep unrelated edits intact. Use an appropriate editing workflow for live scripts or apps; do not treat `.mlx` or `.mlapp` containers as ordinary text files.

## 2. Naming: concise, domain-aware, and consistent

The recurring local style mixes descriptive lower camel case with short domain names and mathematical symbols. It is not uniformly camel case. Use lower camel case for new ordinary local names; preserve existing public names, acronyms, and meaningful exceptions.

| Role | Default and examples |
| --- | --- |
| Ordinary variables | Name the quantity or role: `spikeTimes`, `validTrials`, `trialTable`, `exportPath`. Prefer a specific noun over `data2` or `resultFinal`. |
| Current item | Use the familiar `this...` form where useful: `thisTrial`, `thisEvt`, `thisAnimal`, `thisArea`. Do not add an alias that merely repeats an already clear expression. |
| Counts | Use `n...`: `nTrials`, `nUnits`, `nBlocks`, `nComp`. Preserve established short forms such as `nAn` in existing code. |
| Short loop indices | Keep `ii`, `jj`, `kk` for small, obvious scopes. Domain loops may use `aa`, `bb`, `tt`, `uu`, `ee`, or `ar` when their meanings are immediately clear. |
| Long or ambiguous loops | Use `trialIdx`, `unitIdx`, `blockIdx`, or `fieldIdx`. Do not force a verbose iterator into every three-line loop. |
| Positions, IDs, and masks | For new names, use `...Idx` for array positions, `...ID` for external identifiers, and `...Mask` or `is...` for logical selections. Existing code sometimes uses `Idx` for logical masks: inspect the value before describing or renaming it. |
| Logical values | Prefer positive names such as `isValid`, `hasEvents`, `useSmoothing`, and `keepTrials`. Avoid double negatives. This is a recommended clarification, not a uniformly observed convention. |
| Domain shorthand | Keep familiar `evt`, `spk`, `blk`/`bl`, `an`, `fs`, `pars`, `cond`, `traj`, `ax`, and `g` in a clear scope. Define unfamiliar abbreviations once. |
| Mathematical arrays | Keep useful `X`, `Y`, `C`, `W`, `D`, and `t`. State what their axes and units mean at the boundary or construction point. |
| Units | Where ambiguity is plausible, use suffixes such as `windowSec`, `binWidthMs`, `sampleIdx`, and `rateHz`. Preserve familiar `fs` with a documented unit. Do not assume a variable named `time` is in seconds. |
| Temporary values | `tmp` is acceptable for one short transformation. Use a meaningful name if the value spans a substantial block or survives several conceptual steps. |
| Functions | Use a descriptive action or quantity: `computeTrialRate`, `getSpikeTimes`, `plotTrialRates`, `exportEventTimes`, `isValidTrial`. New functions should have names that reflect their work; do not rename existing `get...` functions just because they also compute. |
| Classes and properties | For a new class, prefer a noun in UpperCamelCase. Follow the established property convention and `self`/`obj` choice in an existing class. These are defaults, not permission to rename a public interface. |
| Settings and constants | Prefer named, meaningful settings such as `pars.binWidthMs` or `maxIterations`. Follow existing constant conventions. Do not impose ALL_CAPS on every fixed value or introduce a large configuration object for two arguments. |

Iterator meanings are contextual. In the reviewed scripts, `aa` can identify animals in one block and areas in another; `bb` can hold an object rather than an integer. Never infer meaning from spelling alone. MATLAB `for` iterates over columns: preserve the expression and orientation when editing a loop.

Do not introduce names that hide common functions, such as `mean`, `sum`, `table`, `size`, `path`, or `norm`. Use `ii`/`jj` for new generic indices and `1i`/`1j` when expressing the imaginary unit. [MathWorks naming guidance](https://www.mathworks.com/help/matlab/matlab_prog/variable-names.html)

The scope-sensitive naming principle and `n...` count prefix agree with the [Nicholson/Johnson community guide](https://www.mathworks.com/matlabcentral/mlc-downloads/downloads/submissions/45047/versions/11/previews/html/htmlPublish.html). Its exact iterator, structure, and constant conventions are not adopted wholesale; local clarity determines those choices here.

## 3. Layout and readable MATLAB

- Use four spaces per nesting level in new code. Match a consistent existing file; avoid whole-file formatting churn. Preserve its encoding and line endings.
- Use one statement per line by default and semicolons for routine assignments in new code. Keep intentional command-window output. During a readability pass, preserve output-suppression behaviour.
- Put spaces around assignments and comparisons and after commas. Keep mathematical expressions compact when clear. Preserve whitespace that affects array construction or command syntax.
- Separate conceptual steps with one blank line. Use `%%` for meaningful interactive stages, for example `%% Assemble the trial table` or `%% Plot rates by animal`.
- Preserve existing section boundaries during a readability pass: users may execute sections independently. Use ordinary `%` comments for smaller steps. Avoid empty headings, decorative separator bars, and numbered stages that become stale.
- Aim for lines around 100 characters; this is a soft editorial default. Wrap long calls with `...` at argument boundaries and indent continuations consistently. Do not distort a readable expression merely to satisfy a column count.
- Prefer explicit branches and short guards over several statements compressed onto one line. Keep nesting shallow without scattering the logic across trivial helpers.
- Keep ordinary indexing, `cat`, `cellfun`, `arrayfun`, and matrix operations when readable. Use a loop when it makes a multi-step operation easier to inspect. Neither vectorization nor avoiding loops is a style objective by itself.
- In new code, prefer string scalars for ordinary text when the supported release and receiving API permit them. Preserve required character vectors, cell arrays of character vectors, and external field types. Do not mass-convert quote styles or name-value syntax.

## 4. Comments: write for the researcher returning to the code

Use short, concrete English sentences. A useful comment helps a competent reader recover the purpose, data layout, assumption, or consequence of a block. It should sound like a colleague explaining the computation. Do not imitate typos, vague headings, frustration, personal anecdotes, or an invented development history.

Use `% ` followed by a capital letter for ordinary prose. Complete sentences normally end with a period; section titles, unit labels, and short field descriptions need not. Place a comment directly above the block it explains and at the same indentation. Use inline comments sparingly for a unit, shape, or boundary convention.

Comment when the reader needs to know:

- What rows, columns, dimensions, cells, and table rows represent.
- Whether times are samples, seconds, milliseconds, or relative to a specific event.
- Which observations enter the calculation and how missing, duplicated, or excluded observations are handled.
- Why a branch, threshold, offset, ordering constraint, or algorithmic choice exists, when that reason is known.
- The aggregation axis, denominator, normalization, alignment, or weighting that defines a result.
- A material side effect, such as changing object state, creating a figure, or writing a file.

Do not narrate obvious syntax, add a comment to every line, or expand every short name into a sentence. There is no target comment-to-code ratio. Prefer direct verbs: "Count", "Align", "Keep", "Skip", "Convert", "Plot". Avoid boilerplate such as "This section performs the necessary processing", and unsupported claims such as "robust", "optimal", or "ensures correctness".

Every factual comment must follow from the implementation, an inspected dependency, or an authoritative project record. An existing comment is evidence to check. Do not invent units, assumptions, defaults, scientific rationales, supported inputs, or guarantees. If the reason is unknown, describe the operation accurately and report the unresolved question. Use a focused `TODO` only when it records a real, actionable uncertainty.

Preserve useful comments in another language unless translation is requested or their meaning is clear. Preserve attribution, references, analyzer directives, and genuine caveats. Use version control for change history; do not add dated agent logs to function headers.

These priorities follow the community guide's emphasis on intent, limitations, and side effects in [comments](https://sites.google.com/site/matlabstyleguidelines/layout-documentation/comments), with local examples below. MATLAB comment delimiters and continuation syntax remain language constraints, not formatting preferences. [MathWorks comment syntax](https://www.mathworks.com/help/matlab/matlab_prog/comments.html)

### Examples of the intended voice

The following short snippets illustrate comment style; their variables come from the surrounding computation.

**Explain the data relationship.** Adapted from the inspected `getPerTrialOutcome.m`, where both input vectors are columns:

```matlab
% Count recorded GraspStarted events for each trial.
nAttempts = sum(attemptTrials' == allTrials, 2);
```

This is more informative than `% Sum the comparison`. It does not turn an event count into an unsupported claim about movement quality or motor initiation.

**State the exact guard.** From the inspected `getCorrectedEvts.m`:

```matlab
% Skip this trial when more than one reference event is present.
if sum(thisTrialZeroIdx) > 1
```

Do not write "Require exactly one reference event": that condition does not reject zero events. During a comment-only task, flag the discrepancy instead of changing the guard.

**State dimensions and a boundary choice.** An illustrative new-code fragment:

```matlab
% Include the left edge only, so adjacent windows do not count a spike twice.
spikeMask = spikeTimes >= windowSec(1) & spikeTimes < windowSec(2);
```

Use that explanation only when the implementation and intended window convention support it. Do not retrofit a half-open interval into existing code as a style change.

**Replace generic labels with information, or omit them.**

```matlab
% Unhelpful: Initialize the results matrix.
trialRateHz = nan(nTrials, nUnits);

% Useful if uncomputed entries are deliberately retained as NaN:
% Rows are trials; columns are units. Uncomputed rates remain NaN.
trialRateHz = nan(nTrials, nUnits);
```

These are alternatives, not two allocations to copy together. NaN must not silently stand for both missing data and a measured zero.

## 5. Function help and script headers

Reusable functions should have a contiguous `%` help block immediately below the declaration, before executable statements. Start with the actual function name and a one-line purpose. An uppercase summary name is acceptable when it matches nearby help text; executable examples must use the real case-sensitive name. Keep blank lines inside the help block as `%` lines; an ordinary blank line ends the block. [MathWorks help convention](https://www.mathworks.com/help/matlab/matlab_prog/add-help-for-your-program.html)

Include only information the interface needs: a real call signature, input/output meanings and units, important shape/type requirements, actual defaults, empty/missing behaviour, and material side effects. Add an example or `See also` when useful. A small helper can have a two-line description; do not copy a long Inputs/Outputs/Notes template into every helper. Check examples against the actual parser and implementation.

The following is a complete illustrative function for new code. It demonstrates a clear numerical contract without changing any reviewed analysis. Save it as `computeTrialRate.m` if using it. It deliberately accepts nonempty double matrices of finite nonnegative integer counts and a positive finite double bin width; it rejects missing data and does not convert input types.

```matlab
function trialRateHz = computeTrialRate(spikeCounts, binWidthSec)
% computeTrialRate Calculate one mean firing rate per trial.
%   trialRateHz = computeTrialRate(spikeCounts, binWidthSec)
%
%   spikeCounts is an nTrials-by-nBins double matrix of finite,
%   nonnegative integer counts for one unit. Both dimensions must be nonzero.
%   binWidthSec is a positive finite double scalar in seconds; all bins
%   have this width and are fully observed.
%
%   trialRateHz is an nTrials-by-1 double vector in spikes/s. Zero counts
%   give a zero rate. Empty or nonfinite inputs are rejected.
%
%   Example:
%       trialRateHz = computeTrialRate([0 1; 2 0], 0.5); % [1; 2] Hz

    validateattributes(spikeCounts, {'double'}, ...
        {'2d', 'nonempty', 'real', 'finite', 'nonnegative', 'integer'}, ...
        mfilename, 'spikeCounts', 1);
    validateattributes(binWidthSec, {'double'}, ...
        {'scalar', 'real', 'finite', 'positive'}, ...
        mfilename, 'binWidthSec', 2);

    nBins = size(spikeCounts, 2);
    windowDurationSec = nBins * binWidthSec;

    % Divide by the full observed window, including bins with no spikes.
    trialRateHz = sum(spikeCounts, 2) / windowDurationSec;
end
```

For a substantial script, state its purpose, required inputs or workspace objects, and outputs or side effects near the top. Organize its stages with useful `%%` headings. New scripts should obtain inputs explicitly; an existing interactive script may intentionally depend on a prepared workspace. Document that dependence rather than inserting `clear`, `load`, or setup commands during a readability pass.

For classes, document their public purpose and non-obvious state or method contracts. Keep property comments near the property. Do not make an architectural essay out of each method.

## 6. Programming practices for new or functionally changed code

These are implementation defaults. They do not authorize behavioural changes during a comment-only task.

### Structure and interfaces

- Put reusable computation in small, cohesive functions with explicit inputs and outputs. Keep scripts useful for orchestration and interactive exploration. Separate calculation from plotting and file access when that makes the calculation easier to reuse or verify.
- Prefer a local helper to a nested function when shared enclosing state is unnecessary. Create a helper around a meaningful operation, a difficult algorithm, or actual reuse; do not fragment straightforward code into one-line wrappers.
- Prefer functions and simple structs to new classes unless state, lifecycle, or an existing object model justifies a class. Follow the project architecture before introducing packages, factories, or other abstractions.
- Validate public inputs and file boundaries where failure would be misleading. Check relevant dimensions, units, types, finite values, and matching IDs. Avoid duplicating expensive validation inside every inner loop.
- Use an `arguments` block when it fits the supported release and desired contract; use `validateattributes`, `inputParser`, or explicit checks when more appropriate. Class and size declarations in an `arguments` block can convert values or reshape inputs. Do not add one to legacy code assuming it is behaviour-neutral. [MathWorks argument validation](https://www.mathworks.com/help/matlab/matlab_prog/function-argument-validation-1.html)
- Give errors an informative message and, for reusable code, a stable project/function identifier. Catch errors only to recover deliberately or add useful context. Do not silently return empty arrays or continue after unexpected failures. For intentional skips, record what was skipped and why.

### Arrays and numerical meaning

- Use `numel(x)` for an element count and `size(X, dim)` for a specific dimension. Use `length` only when the intended contract really is the largest dimension, usually a known vector.
- Make reduction dimensions explicit when they define the calculation: `mean(X, 2)`, not an unexplained `mean(X)`. Avoid dimension-dependent behaviour from `squeeze` unless that behaviour is intended. Check singleton cases.
- Distinguish element-wise operations (`.*`, `./`, `.^`) from matrix operations. Use `.'` for a nonconjugating transpose and `'` for a conjugating transpose when that is what the calculation requires.
- Use `&&`/`||` for scalar control-flow conditions; use `&`/`|` for element-wise masks. State or validate shape assumptions before relying on implicit expansion.
- Define policies for empty inputs, missing observations, NaNs, infinities, zero denominators, and degenerate data. Do not add `omitnan`, clipping, an `eps` denominator, or a zero replacement merely to make a result finite.
- Prefer appropriate linear solvers to forming an explicit matrix inverse just to solve a system. Consider conditioning, rank, and numerical tolerance where relevant. A name such as `R2` is not evidence that a formula computes a coefficient of determination.
- Keep stable identifiers separate from array positions. Join tables using explicit scientific keys where needed; check expected uniqueness and unmatched records. Preserve unit/trial ordering, category definitions, and table schemas at interfaces.

### Performance and resources

- Preallocate when output size is known or reasonably bounded, using an appropriate type and representation. Accumulate chunks or cells and concatenate once when size is genuinely variable. Do not fill unobserved scientific quantities with measured-looking zeros. [MathWorks preallocation](https://www.mathworks.com/help/matlab/matlab_prog/preallocating-arrays.html)
- Use straightforward array operations where they improve clarity and efficiency. Keep a clear loop when vectorization would create large temporary arrays or obscure the computation. Do not assume `arrayfun`/`cellfun` is faster than a loop; measure important paths.
- Move invariant work out of loops when safe. Profile before adding caches, parallel workers, or GPU dependencies. Keep the simplest implementation that meets the task's scale. [MathWorks performance guidance](https://www.mathworks.com/help/matlab/matlab_prog/techniques-for-improving-performance.html)
- In new code, avoid hidden global state, `eval`, routine `clear all`, and changes to the working directory. Build paths with `fullfile`; take data/output roots from arguments or a small configuration rather than a personal absolute path.
- Load needed variables explicitly into a struct, for example `loaded = load(inputPath, 'spikeCounts');`. Save intended outputs and configuration explicitly, rather than dumping the caller's workspace.
- In functions that open files or own temporary resources, check acquisition success and keep a local `onCleanup` object to release the resource on exit. Its lifetime determines cleanup; a persistent script workspace is not the same as function scope. [MathWorks onCleanup](https://www.mathworks.com/help/matlab/ref/oncleanup.html)
- Pass axes handles to reusable plotting functions and return useful graphics handles. Do not close unrelated figures or depend on whichever axes happen to be current.

## 7. Scientific meaning and reproducibility

This section governs scientific code; it does not turn a style task into a new analysis.

Document the quantity actually computed: its observation level, denominator, window, units, exclusions, aggregation, normalization, and alignment. Distinguish an event count, trial probability, mean rate, geometric measure, and model score. Keep animal, session, unit, trial, and time-bin identifiers available through transformations.

For a study application, the study's current charter, decision records, and validated numerical outputs govern scientific definitions and analysis status. Legacy scripts used for style are not authoritative results. Do not infer endpoint definitions or scientific validity from a variable name or old comment. If authoritative records are unavailable, describe operational behaviour and state the unresolved interpretation.

When implementing analyses, respect the documented biological replicate and dependence structure. Hold out complete animals for prediction across animals; fit preprocessing and feature selection within the training data. A style pass must not change models, comparisons, multiplicity, smoothing, trial selection, latent dimension, scaling, alignment, or missing-data rules.

For stochastic analyses, make the seed or random-stream policy explicit at the appropriate entry point and record it. Do not reseed every loop iteration or introduce random draws as an incidental plotting change. Preserve configuration, source-data identity, exclusions, software versions, and numerical outputs needed to reproduce the result, in proportion to the task. Plot locked outputs when the project requires them.

Comments and figure labels must not turn association into causation, non-significance into preservation, or repeated observations into independent animals. Report implementation limitations without inventing a biological explanation.

## 8. Preserve behaviour during readability work

Do not change algorithms, arithmetic order, indexing, dimensions, transposes, concatenation, data types, missing-value handling, random draws, parallel execution, or side effects under a cosmetic label. Even apparently harmless changes to semicolons, section boundaries, or table construction can affect observable behaviour.

Do not rename public functions, files, class members, struct fields, table variables, saved variables, event labels, configuration keys, or externally visible names without an authorized interface change. Treat script variables as potential workspace interfaces.

A local rename requires inspection of the complete scope, including nested/anonymous functions and callbacks. Check name-dependent uses in `load`, `save`, `eval`, `evalin`, `assignin`, `clearvars`, and implicit table variable naming. If those dependencies are unresolved, keep the name and improve its documentation.

Do not add validation, preallocation, helper extraction, caching, or a new abstraction during a comment-only pass. These may be sensible implementation changes, but they can alter behaviour. Preserve commented experimental alternatives unless cleanup is requested; do not silently select one. Keep analyzer and code-generation directives intact. Never use regex-only comment stripping as proof that MATLAB behaviour is unchanged.

## 9. Completion and verification

1. Review the diff for scope, clarity, accurate comments, preserved interfaces, and accidental formatting churn.
2. For changed executable code, run the project's relevant checks and inspect MATLAB Code Analyzer findings. Use `codeIssues` where supported or `checkcode` for compatibility. Do not silence warnings simply to obtain a clean report. [MathWorks Code Analyzer](https://www.mathworks.com/help/matlab/ref/codeissues.html)
3. Verify the changed behaviour with a small meaningful example and the relevant existing tests. For numerical or indexing changes, check the applicable boundary, singleton, empty/missing, invalid-input, and known-answer cases. Add regression tests when a bug or substantive feature warrants them; do not create tests that merely restate formatting choices. MATLAB's test framework supports organized suites. [MathWorks test suites](https://www.mathworks.com/help/matlab/matlab_prog/create-simple-test-suites.html)
4. When numerical equivalence matters, compare against a suitable reference with justified tolerances and controlled randomness. A successful run or clean analyzer report alone does not establish equivalence or scientific validity.
5. For prose-only changes, inspect help text and syntax-sensitive comment placement as needed. Do not run a costly analysis just to validate a sentence. If MATLAB or required data is unavailable, report the checks actually performed and the resulting limit.
6. Report the changes and validation concisely. Separate suspected pre-existing defects and unresolved scientific assumptions from completed style work. Do not claim a test, benchmark, or analysis ran unless it did.

The final code should make its inputs, outputs, data meaning, and important decisions easy to recover without covering obvious operations in prose.

## Use with an agent

Attach this file and identify the requested work. For example:

> Follow MATLAB_STYLE_SPEC.md for the requested MATLAB work. Preserve my compact domain naming and interactive section style. Write comments that explain data meaning, constraints, and decisions. Apply implementation practices to new or functionally changed code; preserve behaviour when improving readability. Report changes, verification, and any unresolved issues.

This portable copy retains version 1.0 of the author's specification. The original external style review excluded NeuralEmbedding as a source. Its application to this repository is recorded in the [28 October 2026 refactor validation](../validation/style-2026-10-28/README.md).
