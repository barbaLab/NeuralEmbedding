function cfg = config(cfg)
% config Configure generic session/area validation and explicit sampling.
%   cfg = execution.config(overrides) accepts only the fields below.
%   Set foldMode to 'random' or 'blocked', or supply keyed splits for every
%   selected session. The empty default does not choose a split policy.
%
%   Extraction: binWidthMs (20), window ([] seconds, full trials), animals
%   and conditions ([] all), areas ([] discovers stored area labels).
%   Selection: matchUnits/matchTrialCounts (false), maxTrials (Inf).
%   Modelling: methods ([PCA FA GPFA]), dimensions ([1 2 3 4 6 8]),
%   outerFolds (5), innerFolds (3), seed (1), fitOptions (struct).
%   engine ('execution.countModels') names a worker callback accepting
%   counts, cfg and context; every count job (session x area) calls it.
%   engine "epochs" runs epoch-model jobs (session x population x fitting
%   epoch) and "taskStructure" runs one task-structure job per session; both
%   take normalized sessions with trial and unit manifests, and their own
%   options in engineOptions (execution.options sections "epoch" and
%   "taskStructure"). engineOptions is otherwise the callback's value-type
%   configuration; engineFiles lists additional external dependencies to
%   hash for resume.
%   fitFinal (true) keeps descriptive fits separate from CV. diagnostics (true)
%   requests count-backend PR; nShuffle (0)
%   disables optional PA; null is 'circularShift'. PR is retained separately.
%
%   splits is a keyed struct array: animal/session, optional trialIds,
%   trialKeys, splitRegistry and outerFoldId. Verified mode requires a
%   validated registry. provenancePolicy is 'provisional' (default) or
%   'verified'. execution and performance use their existing option parsers.
%   Object masks and existing fitted parameters are never configuration.
    if nargin < 1
        cfg = struct();
    end
    defaults = struct('binWidthMs', 20, 'window', [], ...
        'animals', strings(0, 1), 'conditions', strings(0, 1), 'areas', strings(0, 1), ...
        'methods', ["PCA", "FA", "GPFA"], 'dimensions', [1 2 3 4 6 8], ...
        'seed', 1, 'outerFolds', 5, 'innerFolds', 3, 'foldMode', "", ...
        'matchUnits', false, 'matchTrialCounts', false, 'maxTrials', Inf, ...
        'fitOptions', struct(), 'fitFinal', true, 'diagnostics', true, ...
        'nShuffle', 0, 'null', 'circularShift', ...
        'engine', "execution.countModels", 'engineOptions', struct(), ...
        'engineFiles', strings(0, 1), 'splits', struct([]), ...
        'provenancePolicy', 'provisional', 'execution', struct(), 'performance', struct(), ...
        'useParallel', false);
    assert(isstruct(cfg) && isscalar(cfg) && ...
        isempty(setdiff(fieldnames(cfg), fieldnames(defaults))), ...
        'execution:Config', 'Unknown configuration field; see help execution.config.');
    for field = string(fieldnames(defaults))'
        if ~isfield(cfg, field)
            cfg.(field) = defaults.(field);
        end
    end
    for field = ["animals", "conditions", "areas", "methods", "engineFiles"]
        cfg.(field) = reshape(string(cfg.(field)), 1, []);
        assert(~any(ismissing(cfg.(field)) | strlength(strtrim(cfg.(field))) == 0) && ...
            numel(unique(cfg.(field))) == numel(cfg.(field)), ...
            'execution:Config', '%s must contain unique nonempty labels.', field);
    end
    assert(~isempty(cfg.methods) && all(arrayfun(@(x)isvarname(char(x)), cfg.methods)), ...
        'execution:Config', 'Methods must be nonempty valid MATLAB field names.');
    validateattributes(cfg.dimensions, {'numeric'}, ...
        {'real', 'finite', 'vector', 'nonempty', 'integer', 'positive'});
    cfg.dimensions = unique(cfg.dimensions(:)');
    validateattributes(cfg.seed, {'numeric'}, ...
        {'real', 'finite', 'scalar', 'integer', 'nonnegative', '<=', 2^32-1});
    for field = ["outerFolds", "innerFolds"]
        validateattributes(cfg.(field), {'numeric'}, {'real', 'finite', 'scalar', 'integer', '>=', 2});
    end
    validateattributes(cfg.binWidthMs, {'numeric'}, {'real', 'finite', 'scalar', 'positive'});
    validateattributes(cfg.maxTrials, {'numeric'}, {'real', 'scalar', 'positive'});
    assert(isinf(cfg.maxTrials) || cfg.maxTrials == fix(cfg.maxTrials), ...
        'execution:Config', 'maxTrials must be an integer or Inf.');
    validateattributes(cfg.nShuffle, {'numeric'}, ...
        {'real', 'finite', 'scalar', 'integer', 'nonnegative'});
    for field = ["matchUnits", "matchTrialCounts", "fitFinal", "diagnostics"]
        validateattributes(cfg.(field), {'logical'}, {'scalar'});
    end
    if ~isempty(cfg.window)
        validateattributes(cfg.window, {'numeric'}, {'real', 'finite', 'vector', 'numel', 2});
        assert(cfg.window(2) > cfg.window(1), 'execution:Config', 'Window must increase.');
    end
    cfg.foldMode = string(cfg.foldMode);
    assert(isscalar(cfg.foldMode) && ismember(cfg.foldMode, ["", "random", "blocked"]), ...
        'execution:Config', 'Use random/blocked folds or explicit session splits.');
    cfg.engine = string(cfg.engine);
    assert(isscalar(cfg.engine) && ~ismissing(cfg.engine) && ...
        ~isempty(regexp(char(cfg.engine), '^[A-Za-z]\w*(\.[A-Za-z]\w*)*$', 'once')), ...
        'execution:Engine', 'engine must name a function on the worker path, without captured handles.');
    switch cfg.engine
        case "epochs"
            cfg.engineOptions = execution.options(cfg.engineOptions, "epoch");
        case "taskStructure"
            cfg.engineOptions = execution.options(cfg.engineOptions, "taskStructure");
    end
    if cfg.engine == "execution.countModels"
        cfg.methods = upper(cfg.methods);
        assert(numel(unique(cfg.methods)) == numel(cfg.methods), ...
            'execution:Config', 'Duplicate count-model methods.');
        assert(all(ismember(cfg.methods, ["PCA", "FA", "GPFA"])), ...
            'execution:Config', 'countModels supports PCA, FA and GPFA; select another engine for other methods.');
        cfg.fitOptions = embedding.options(cfg.fitOptions);
    end
    for field = ["fitOptions", "engineOptions", "performance"]
        assert(isstruct(cfg.(field)) && isscalar(cfg.(field)), ...
            'execution:Config', '%s must be a scalar struct.', field);
    end
    assert(isstruct(cfg.splits), 'execution:Config', 'splits must be a keyed struct array.');
    cfg.provenancePolicy = validatestring(cfg.provenancePolicy, {'provisional', 'verified'});
    cfg.execution = execution.options(cfg.execution);
    cfg.useParallel = strcmp(cfg.execution.ExecutionMode, 'inner');
    execution.internal.assertValues(cfg);
end
