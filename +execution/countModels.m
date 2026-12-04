function result = countModels(D, cfg, context)
% countModels Fit the existing PCA/FA/GPFA validation backend.
%   result = execution.countModels(counts, cfg, context) is a worker callback.
%   Counts are units-by-bins cells; context supplies seed, binWidthMs, ordered
%   unitIds/trialIds/groupIds and per-session cv fields (splitRegistry,
%   trialIds, outerFoldId). Validation is one nested embedding.crossValidate
%   run; every fold records its fit-quality verdict without gating or refits,
%   and exclusion is left to embedding.cvGate. The final full-data fit of
%   each method uses the dimension selected by a flat run of the same engine
%   on all trials. cfg.useParallel runs the CV tasks on a process pool within
%   the optional cfg.parallelExecution limits (MaxWorkers, MaxInFlight,
%   AvailableRAMBytes, MaxEstimatedRAMFraction). It returns complete validation and models structs,
%   without graphics, handles or file writes.
%   The generic scheduler may select another named callback with this contract.
    methods = upper(string(cfg.methods));
    assert(all(ismember(methods, ["PCA", "FA", "GPFA"])), ...
        'execution:Methods', 'The countModels backend supports PCA, FA and GPFA.');
    if isfield(cfg, 'engineOptions')
        assert(isempty(fieldnames(cfg.engineOptions)), ...
            'execution:EngineOptions', 'countModels has no extra engineOptions; use fitOptions.');
    end
    p = embedding.options(cfg.fitOptions);
    assert(isempty(p.unitIds) || isequal(string(p.unitIds(:)), string(context.unitIds(:))), ...
        'execution:UnitOrder', 'fitOptions.unitIds conflicts with the dispatched unit order.');
    p.binWidthMs = context.binWidthMs;
    p.unitIds = context.unitIds;
    mode = cfg.foldMode;
    if strlength(string(mode)) == 0
        mode = 'blocked'; % Explicit assignments/registry supply the actual partitions.
    end
    opt = struct('design', "nested", 'folds', cfg.outerFolds, 'innerFolds', cfg.innerFolds, ...
        'seed', context.seed, 'foldMode', mode, 'groupIds', context.groupIds, ...
        'trialIds', string(context.trialIds(:)), 'fitOptions', p, ...
        'quality', struct('gate', false, 'refit', struct('maxAttempts', 1)));
    if cfg.useParallel
        opt.execution = struct('ExecutionMode', 'cohort');
        if isfield(cfg, 'parallelExecution')  % the scheduler's worker and RAM limits
            for f = string(fieldnames(cfg.parallelExecution))'
                opt.execution.(f) = cfg.parallelExecution.(f);
            end
        end
    end
    if isfield(context, 'cv')
        fields = fieldnames(context.cv);
        for ii = 1:numel(fields)
            value = context.cv.(fields{ii});
            if ~(strcmp(fields{ii}, 'trialIds') && isempty(value))  % keep the session's IDs
                opt.(fields{ii}) = value;
            end
        end
    end
    if isfield(cfg, 'performance') && ~isempty(fieldnames(cfg.performance))
        opt.performance = cfg.performance;
    end

    result = struct('validation', embedding.crossValidate(D, methods, cfg.dimensions, opt), ...
        'models', struct(), 'parallelAnalysis', [], 'participationRatio', NaN, ...
        'diagnosticError', '');
    if isfield(context, 'provenanceStatus') && ~isfield(result.validation, 'provenanceStatus')
        result.validation.provenanceStatus = context.provenanceStatus;
    end
    result.validation.trialIds = string(context.trialIds(:));
    result.validation.population = context.population;
    result.validation.scoreSpace = "transformed-count space; see options.fitOptions";
    result.validation.scoreDefinition = "1 - held-out model SSE / training-only baseline SSE";
    if ~isfield(cfg, 'diagnostics') || cfg.diagnostics
        try
            raw = cellfun(@double, D, 'UniformOutput', false);
            if strcmp(p.transform, 'sqrt')
                raw = cellfun(@sqrt, raw, 'UniformOutput', false);
            end
            pr = diagnostics.options('participationRatio');
            pr.standardize = p.standardize;
            result.participationRatio = diagnostics.ParticipationRatio(raw, pr);
            if cfg.nShuffle > 0
                if strcmpi(cfg.null, 'trialShuffle')
                    assert(isfield(context, 'conditions') && ...
                        ~any(ismember(lower(string(context.conditions)), ["unspecified", "unknown"])), ...
                        'embedding:Conditions', 'trialShuffle requires explicit experimental condition labels.');
                end
                pa = diagnostics.options('parallelAnalysis');
                pa.nShuffle = cfg.nShuffle;
                pa.seed = context.seed;
                pa.null = cfg.null;
                pa.standardize = p.standardize;
                pa.useParallel = cfg.useParallel;
                if isfield(context, 'conditions')
                    pa.conditions = context.conditions;
                end
                result.parallelAnalysis = diagnostics.ParallelAnalysis(raw, pa);
            end
        catch ex
            result.diagnosticError = ex.message;
        end
    end
    if isfield(cfg, 'fitFinal') && ~cfg.fitFinal
        return;
    end

    % Full-population fits provide descriptive trajectories, not outer scores.
    % Their dimension comes from a training-only flat CV on all trials.
    flat = opt;
    flat.design = "flat";
    flat.folds = cfg.innerFolds;
    flat.outerFoldId = [];
    selectionCV = [];
    selectionError = '';
    try
        selectionCV = embedding.crossValidate(D, methods, cfg.dimensions, flat);
    catch ex
        selectionError = ex.message;
    end
    for method = methods(:)'
        fitRecord = struct('selection', [], 'model', [], 'inference', [], ...
            'role', "fullData", 'error', '');
        try
            assert(isempty(selectionError), 'embedding:Selection', '%s', selectionError);
            selection = struct('dimension', selectionCV.selectedDimension(selectionCV.methods == method), ...
                'rule', selectionCV.selectionRule, 'nFolds', selectionCV.nFolds, ...
                'byDimension', selectionCV.byDimension(selectionCV.byDimension.method == method, :), ...
                'foldId', selectionCV.outerFoldId, 'provenanceStatus', selectionCV.provenanceStatus);
            fitRecord.selection = selection;
            assert(isfinite(selection.dimension), ...
                'embedding:Selection', 'No validated dimension for final fit.');
            fp = p;
            fp.dimension = selection.dimension;
            fp.seed = context.seed;
            [~, capabilities] = embedding.methods();
            if ~capabilities.presmoothing(capabilities.method == method)
                fp.smoothWidthMs = 0;
            end
            numericalOptions = struct();
            if isfield(cfg, 'performance')
                numericalOptions = cfg.performance;
            end
            [model, inferred] = embedding.fit(D, method, fp, numericalOptions);
            model.trainingTrialIDs = string(context.trialIds(:));
            model.trainingGroupIDs = string(context.groupIds(:));
            model.population = context.population;
            fitRecord.model = model;
            fitRecord.inference = inferred;
            if ~model.fitDiagnostics.converged
                fitRecord.error = 'Final refit did not converge; do not use for downstream metrics.';
            end
        catch ex
            fitRecord.error = ex.message;
        end
        result.models.(method) = fitRecord;
    end
end
