function p = options(p, section)
% OPTIONS Strict options of the count-based API, one section per concern.
%   p = embedding.options(p) validates fit options (below).
%   p = embedding.options(p, "cv") validates embedding.crossValidate options;
%   see the CV OPTIONS block. Fitted models store only fit options.
%   p = embedding.options(p, "gpfaBackend") validates the GPFA solver
%   struct alone (fit option gpfaBackend); see the GPFA BACKEND OPTIONS block.
%
%   DESCRIPTION
%       Validate and merge user-supplied options with defaults. Throws an
%       error on unknown fields. All numeric fields are validated for type
%       and range.
%
%   DEFAULTS:
%       dimension              — 3
%       binWidthMs             — 20
%       transform              — 'sqrt'
%       standardize            — false
%       smoothWidthMs          — 0
%       minRateHz              — 0
%       minActiveTrialFraction — 0
%       unitIds                — [] (auto)
%       seed                   — 1
%       maxIterations          — 200
%       faMaxIterations        — 300
%       tolerance              — 1e-6
%       minVarFraction         — 0.01
%       startTauMs             — 100
%       gpNoise                — 1e-3
%       nStarts                — 1
%       verbose                — false
%       gpfaBackend            — optional GPFA solver struct; see the
%                                GPFA BACKEND OPTIONS block
%
%   INPUTS:
%       p — (optional) user parameter struct
%
%   OUTPUTS:
%       p — validated parameter struct with all defaults filled in
%
%   CV OPTIONS (section "cv"):
%       design               — "nested" (default) or "flat"
%       folds                — 5; outer folds (nested) or the folds (flat)
%       innerFolds           — 3; folds of each outer training set (nested)
%       seed                 — 1; flat fold g fits with seed+g, nested inner
%                              fold g of outer fold f with seed+100*f+g and
%                              the outer refit with seed+100*f; partitions
%                              use seed (outer/flat) and seed+100*f (inner)
%       foldMode             — 'blocked' or 'random'
%       groupIds             — [] (one group per trial); never split
%       outerFoldId          — [] or explicit per-trial outer/flat fold IDs
%       splitRegistry        — [] or embedding.splitRegistry output
%       trialIds             — trial identities (registry keys, records)
%       fitOptions           — fit options shared by every fold
%       score                — "prediction" (masked prediction MSE, default)
%                              or "trialScore" (held-out likelihood)
%       evaluation           — "score" (default) or "latentInference"
%       targets              — "each" (leave-one-neuron-out, default) or a
%                              fraction in (0,1): one seeded target subset
%       compareAcrossMethods — false; true also selects across methods
%                              whose scores are comparable
%       quality              — struct: policy, gate, refit; see
%                              embedding.fitQualityPolicy
%       inference            — GPFA_* infer*/scoreMcSamples overrides
%       keepLatents          — false; keep held-out latents
%       keepModels           — false; keep fold models (outer refits
%                              of nested CV are always kept)
%       execution            — execution.options(p, "gpfa") (task scheduling)
%       performance          — performance.backends
%
%   GPFA BACKEND OPTIONS (fit option gpfaBackend, section "gpfaBackend"):
%       device: auto/cpu/cuda/cuda:N; precision: float64 (default) or float32.
%       mgplvm uses learningRate=.05, mcSamples=5, burnin=100, ard=true.
%       ardThreshold=.01 only defines a relevance diagnostic; output rank is fixed.
%       frequency uses taper='none' (generic upstream demo) or 'hamming'.
%       useCutTrials=false preserves full BlockInverse training sequences.
%       Fit acceptance uses fitWindow=3 stable checks; BlockInverse/frequency
%       reject relative objective decreases > objectiveDecreaseTolerance=1e-6.
%       bGPFA: fitCheckEvery=25, fitMcSamples=32 per independent fixed MC bank,
%       fitParameterTolerance=1e-3. Checks use full-weight ELBO after burnin.
%       Test-time bGPFA inference (separate from training): inferMaxSteps=500,
%       inferLearningRate=.05, inferBurnin=20, inferMcSamples=5, inferTolerance=1e-4
%       (relative loss change over 25 steps; 0 disables), scoreMcSamples=32.
%       minTimescaleMs=0 (frequency GPFA only): lower bound on every GP
%       timescale, applied as a projection after each timescale update. 0 keeps
%       the unconstrained upstream behaviour. Used by embedding.fitWithQuality;
%       a floored fit is a constrained model and its acceptance still requires
%       a non-decreasing objective.
%
%   USAGE:
%       p = options();
%       p = options(userPars);
%       cv = options(struct('design', "flat"), "cv");
%       backend = options(struct('device', "cpu"), "gpfaBackend");

    if nargin == 0
        p = struct();
    end
    if nargin == 2
        switch string(section)
            case "cv"
                p = cvSection(p);
            case "gpfaBackend"
                p = gpfaBackendSection(p);
            otherwise
                error('embedding:Options', 'Unknown options section.');
        end
        return
    end

    assert(isstruct(p) && isscalar(p), 'embedding:Options', 'Options must be a scalar struct.');

    % Defaults
    d = struct(...
        'dimension', 3, ...
        'binWidthMs', 20, ...
        'transform', 'sqrt', ...
        'standardize', false, ...
        'smoothWidthMs', 0, ...
        'minRateHz', 0, ...
        'minActiveTrialFraction', 0, ...
        'unitIds', [], ...
        'seed', 1, ...
        'maxIterations', 200, ...
        'faMaxIterations', 300, ...
        'tolerance', 1e-6, ...
        'minVarFraction', 0.01, ...
        'startTauMs', 100, ...
        'gpNoise', 1e-3, ...
        'nStarts', 1, ...
        'verbose', false, ...
        'gpfaBackend', struct());

    % Reject unknown fields
    unknown = setdiff(fieldnames(p), fieldnames(d));
    assert(isempty(unknown), ...
        'embedding:Options', 'Unknown options: %s', strjoin(unknown, ', '));

    % Fill missing fields with defaults
    for f = string(fieldnames(d))'
        if ~isfield(p, f)
            p.(f) = d.(f);
        end
    end

    p.gpfaBackend = gpfaBackendSection(p.gpfaBackend);

    % Validate numeric ranges
    validateattributes(p.dimension, {'numeric'}, {'scalar', 'integer', 'positive'});
    validateattributes(p.binWidthMs, {'numeric'}, {'scalar', 'finite', 'positive'});
    validateattributes(p.smoothWidthMs, {'numeric'}, {'scalar', 'finite', 'nonnegative'});
    validateattributes(p.minRateHz, {'numeric'}, {'scalar', 'finite', 'nonnegative'});
    validateattributes(p.minActiveTrialFraction, {'numeric'}, {'scalar', '>=', 0, '<=', 1});
    validateattributes(p.nStarts, {'numeric'}, {'scalar', 'positive', 'integer'});
    validateattributes(p.seed, {'numeric'}, {'scalar', 'integer', 'nonnegative'});
    validateattributes(p.maxIterations, {'numeric'}, {'scalar', 'integer', 'positive'});
    validateattributes(p.faMaxIterations, {'numeric'}, {'scalar', 'integer', 'positive'});
    validateattributes(p.tolerance, {'numeric'}, {'scalar', 'finite', 'positive'});
    validateattributes(p.minVarFraction, {'numeric'}, {'scalar', '>', 0, '<', 1});
    validateattributes(p.startTauMs, {'numeric'}, {'scalar', 'finite', 'positive'});
    validateattributes(p.gpNoise, {'numeric'}, {'scalar', '>', 0, '<', 1});
    p.transform = validatestring(p.transform, {'sqrt', 'none'});
    for f = ["standardize", "verbose"]
        v = p.(f);
        assert((isnumeric(v) || islogical(v)) && isscalar(v) && isreal(v) && ismember(v, [0 1]), ...
            'embedding:Options', '%s must be scalar true/false.', f);
        p.(f) = logical(v);
    end
    if ~isempty(p.unitIds)
        if isnumeric(p.unitIds)
            assert(all(isfinite(p.unitIds(:))), 'embedding:UnitIds', 'Unit IDs must be finite.');
        end
        p.unitIds = string(p.unitIds);
        p.unitIds = p.unitIds(:);
        assert(~any(ismissing(p.unitIds) | strlength(strtrim(p.unitIds)) == 0) && ...
            numel(unique(p.unitIds)) == numel(p.unitIds), 'embedding:UnitIds', 'Unit IDs must be unique and nonmissing.');
    end
end

function p = cvSection(p)
% cvSection Validate and complete the embedding.crossValidate section.
    assert(isstruct(p) && isscalar(p), 'embedding:CVOptions', 'CV options must be a scalar struct.');
    d = struct('design', "nested", 'folds', 5, 'innerFolds', 3, 'seed', 1, 'foldMode', 'blocked', ...
        'groupIds', [], 'outerFoldId', [], 'splitRegistry', [], 'trialIds', strings(0, 1), ...
        'fitOptions', struct(), 'score', "prediction", 'evaluation', "score", 'targets', "each", ...
        'compareAcrossMethods', false, 'quality', struct(), 'inference', struct(), ...
        'keepLatents', false, 'keepModels', false, 'execution', struct(), 'performance', struct());
    unknown = setdiff(fieldnames(p), fieldnames(d));
    assert(isempty(unknown), 'embedding:CVOptions', 'Unknown CV options: %s', strjoin(unknown, ', '));
    for f = string(fieldnames(d))'
        if ~isfield(p, f)
            p.(f) = d.(f);
        end
    end
    p.design = string(validatestring(p.design, {'nested', 'flat'}));
    p.score = string(validatestring(p.score, {'prediction', 'trialScore'}));
    p.evaluation = string(validatestring(p.evaluation, {'score', 'latentInference'}));
    p.foldMode = validatestring(p.foldMode, {'blocked', 'random'});
    for f = ["folds", "innerFolds"]
        validateattributes(p.(f), {'numeric'}, {'scalar', 'real', 'finite', 'integer', '>=', 2});
    end
    validateattributes(p.seed, {'numeric'}, {'scalar', 'real', 'finite', 'integer', 'nonnegative'});
    assert(p.seed+100*p.folds+p.innerFolds <= 2^32-1, 'embedding:CVOptions', ...
        'seed plus fold offsets exceeds the supported stream range.');
    if isnumeric(p.targets)
        validateattributes(p.targets, {'numeric'}, {'scalar', '>', 0, '<', 1});
    else
        assert(strcmpi(p.targets, "each"), 'embedding:CVOptions', 'targets must be "each" or a fraction.');
        p.targets = "each";
    end
    for f = ["compareAcrossMethods", "keepLatents", "keepModels"]
        assert((islogical(p.(f)) || isnumeric(p.(f))) && isscalar(p.(f)) && ismember(p.(f), [0 1]), ...
            'embedding:CVOptions', '%s must be scalar true/false.', f);
        p.(f) = logical(p.(f));
    end
    assert(p.evaluation == "score" || p.design == "flat", 'embedding:CVOptions', ...
        'latentInference has no score to select with; use design "flat".');
    assert(isstruct(p.inference) && isscalar(p.inference), 'embedding:CVOptions', 'inference must be a struct.');
    p.trialIds = string(p.trialIds(:));
    p.fitOptions = embedding.options(p.fitOptions);
    p.quality = cvQuality(p.quality);
    p.execution = execution.options(p.execution, "gpfa");
    p.performance = performance.backends(p.performance);
end

function p = gpfaBackendSection(p)
% gpfaBackendSection Validate and complete the GPFA solver struct.
    d = struct('device', 'auto', 'precision', 'float64', 'learningRate', .05, ...
        'mcSamples', 5, 'burnin', 100, 'ard', true, 'ardThreshold', .01, ...
        'useCutTrials', false, 'taper', 'none', 'inferMaxSteps', 500, ...
        'inferLearningRate', .05, 'inferBurnin', 20, 'inferMcSamples', 5, ...
        'inferTolerance', 1e-4, 'scoreMcSamples', 32, ...
        'fitWindow', 3, 'objectiveDecreaseTolerance', 1e-6, ...
        'fitCheckEvery', 25, 'fitMcSamples', 32, 'fitParameterTolerance', 1e-3, ...
        'minTimescaleMs', 0);
    assert(isstruct(p) && isscalar(p), 'embedding:BackendOptions', ...
        'gpfaBackend must be a scalar struct.');
    assert(isempty(setdiff(fieldnames(p), fieldnames(d))), ...
        'embedding:BackendOptions', 'Unknown gpfaBackend option.');
    for f = string(fieldnames(d))'
        if ~isfield(p, f)
            p.(f) = d.(f);
        end
    end
    p.device = char(string(p.device));
    assert(isscalar(string(p.device)) && ...
        ~isempty(regexp(p.device, '^(auto|cpu|cuda(:[0-9]+)?)$', 'once')), ...
        'embedding:BackendOptions', 'Use device auto, cpu, cuda or cuda:N.');
    p.precision = validatestring(p.precision, {'float64', 'float32'});
    p.taper = validatestring(p.taper, {'none', 'hamming'});
    validateattributes(p.learningRate, {'numeric'}, {'scalar', 'real', 'finite', 'positive'});
    validateattributes(p.mcSamples, {'numeric'}, {'scalar', 'integer', 'positive'});
    validateattributes(p.burnin, {'numeric'}, {'scalar', 'integer', 'positive'});
    validateattributes(p.ardThreshold, {'numeric'}, {'scalar', '>', 0, '<=', 1});
    for f = ["inferMaxSteps", "inferBurnin", "inferMcSamples", "scoreMcSamples"]
        validateattributes(p.(f), {'numeric'}, {'scalar', 'integer', 'positive'});
    end
    validateattributes(p.inferLearningRate, {'numeric'}, {'scalar', 'real', 'finite', 'positive'});
    validateattributes(p.inferTolerance, {'numeric'}, {'scalar', 'real', 'finite', 'nonnegative'});
    for f = ["fitWindow", "fitCheckEvery", "fitMcSamples"]
        validateattributes(p.(f), {'numeric'}, {'scalar', 'real', 'finite', 'integer', 'positive'});
    end
    validateattributes(p.objectiveDecreaseTolerance, {'numeric'}, {'scalar', 'real', 'finite', 'nonnegative'});
    validateattributes(p.fitParameterTolerance, {'numeric'}, {'scalar', 'real', 'finite', 'positive'});
    validateattributes(p.minTimescaleMs, {'numeric'}, {'scalar', 'real', 'finite', 'nonnegative'});
    for f = ["ard", "useCutTrials"]
        validateattributes(p.(f), {'logical'}, {'scalar'});
    end
end

function quality = cvQuality(spec)
% cvQuality Explicit quality settings shared by every fold task.
    assert(isstruct(spec) && isscalar(spec), 'embedding:CVOptions', 'quality must be a scalar struct.');
    if all(isfield(spec, {'policy', 'gate', 'refit'})) && isstruct(spec.policy) && isfield(spec.policy, 'refit')
        quality = spec;  % already resolved (a stored result's options)
        return
    end
    unknown = setdiff(fieldnames(spec), {'policy', 'gate', 'refit'});
    assert(isempty(unknown), 'embedding:CVOptions', 'Unknown quality option: %s', strjoin(unknown, ', '));
    policy = embedding.fitQualityPolicy();
    if isfield(spec, 'policy') && ~isempty(spec.policy)
        policy = spec.policy;
        if ~isstruct(policy) || ~isfield(policy, 'refit')
            policy = embedding.fitQualityPolicy(policy);
        end
    end
    gate = policy.gateCV;
    if isfield(spec, 'gate') && ~isempty(spec.gate)
        gate = logical(spec.gate);
    end
    refit = policy.refit;
    if isfield(spec, 'refit') && ~isempty(spec.refit)
        refit = embedding.fitQualityPolicy(struct('refit', spec.refit)).refit;
    end
    if ~policy.enabled
        gate = false;
        refit.maxAttempts = 1;
    end
    quality = struct('policy', policy, 'gate', gate, 'refit', refit);
end
