function p = options(p, section)
% OPTIONS Strict options of the count-based API, one section per concern.
%   p = embedding.options(p) validates fit options (below).
%   p = embedding.options(p, "cv") validates embedding.crossValidate options;
%   see the CV OPTIONS block. Fitted models store only fit options.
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
%       gpfaBackend            — optional GPFA solver struct; see
%                                embedding.gpfaBackendOptions
%
%   INPUTS:
%       p — (optional) user parameter struct
%
%   OUTPUTS:
%       p — validated parameter struct with all defaults filled in
%
%   CV OPTIONS (section "cv"):
%       design               â€” "nested" (default) or "flat"
%       folds                â€” 5; outer folds (nested) or the folds (flat)
%       innerFolds           â€” 3; folds of each outer training set (nested)
%       seed                 â€” 1; flat fold g fits with seed+g, nested inner
%                              fold g of outer fold f with seed+100*f+g and
%                              the outer refit with seed+100*f; partitions
%                              use seed (outer/flat) and seed+100*f (inner)
%       foldMode             â€” 'blocked' or 'random'
%       groupIds             â€” [] (one group per trial); never split
%       outerFoldId          â€” [] or explicit per-trial outer/flat fold IDs
%       splitRegistry        â€” [] or embedding.splitRegistry output
%       trialIds             â€” trial identities (registry keys, records)
%       fitOptions           â€” fit options shared by every fold
%       score                â€” "prediction" (masked prediction MSE, default)
%                              or "trialScore" (held-out likelihood)
%       evaluation           â€” "score" (default) or "latentInference"
%       targets              â€” "each" (leave-one-neuron-out, default) or a
%                              fraction in (0,1): one seeded target subset
%       compareAcrossMethods â€” false; true also selects across methods
%                              whose scores are comparable
%       quality              â€” struct: policy, gate, refit; see
%                              embedding.fitQualityPolicy
%       inference            â€” GPFA_* infer*/scoreMcSamples overrides
%       keepLatents          â€” false; keep held-out latents
%       keepModels           â€” false; keep fold models (outer refits
%                              of nested CV are always kept)
%       execution            â€” execution.gpfaOptions (task scheduling)
%       performance          â€” performance.backends
%
%   USAGE:
%       p = options();
%       p = options(userPars);
%       cv = options(struct('design', "flat"), "cv");

    if nargin == 0
        p = struct();
    end
    if nargin == 2
        assert(strcmp(section, "cv"), 'embedding:Options', 'Unknown options section.');
        p = cvSection(p);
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

    p.gpfaBackend = embedding.gpfaBackendOptions(p.gpfaBackend);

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
    p.execution = execution.gpfaOptions(p.execution);
    p.performance = performance.backends(p.performance);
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
