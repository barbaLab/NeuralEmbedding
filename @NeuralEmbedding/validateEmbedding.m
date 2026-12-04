function cv = validateEmbedding(obj, methodNames, dimensions, varargin)
% validateEmbedding Validate one selected area through the shared worker engine.
%   cv = ne.validateEmbedding(methodNames, dimensions, cvOptions) retains the
%   scalar compatibility API and appends CV history without replacing Model.
%   Use validateNE for an array, explicit sampling, checkpoints or scheduling.
%   This facade delegates to execution.analyzeSessionArea/countModels; it does
%   not implement CV. All trials and the full unmasked time window are required.
    assert(isscalar(obj) && sum(ismember(obj.UArea, obj.aMask_)) == 1, ...
        'NeuralEmbedding:Area', 'Select exactly one area.');
    assert(isscalar(varargin) && isstruct(varargin{1}), ...
        'NeuralEmbedding:CVOptions', 'Pass one explicit struct of embedding.options(..., "cv") fields.');
    options = varargin{1};
    assert(isfield(options, 'foldMode') || isfield(options, 'splitRegistry') || ...
        isfield(options, 'outerFoldId'), 'NeuralEmbedding:SplitPolicy', ...
        'Specify blocked/random folds, a split registry or explicit outer IDs.');
    options = embedding.options(options, "cv");
    assert(~obj.Reproject && obj.postkern == 0 && all(obj.cMask) && ...
        all(cellfun(@(x)all(x(:)), obj.tMask)), ...
        'NeuralEmbedding:TrialSelection', ...
        'Validation requires all trials and an unmasked binned time window.');
    area = obj.UArea(ismember(obj.UArea, obj.aMask_));
    p = options.fitOptions;
    p.binWidthMs = obj.BinWidth;
    p.transform = 'none';
    if obj.useSqrt
        p.transform = 'sqrt';
    end
    p.standardize = obj.zscore;
    p.minRateHz = obj.FRateLim;
    p.minActiveTrialFraction = obj.acceptanceRatio;
    % The worker binds the actual area-specific unit order.
    p.unitIds = [];
    cfg = execution.config(struct('binWidthMs', obj.BinWidth, ...
        'methods', upper(string(methodNames)), 'dimensions', dimensions, ...
        'foldMode', options.foldMode, 'seed', options.seed, ...
        'outerFolds', options.folds, 'innerFolds', options.innerFolds, ...
        'fitOptions', p, 'fitFinal', false, 'diagnostics', false));
    cfg.useParallel = options.execution.ExecutionMode == "cohort";
    cfg.parallelExecution = rmfield(options.execution, setdiff(fieldnames(options.execution), ...
        {'MaxWorkers', 'MaxInFlight', 'AvailableRAMBytes', 'MaxEstimatedRAMFraction'}));
    cfg.performance = options.performance;
    session = extract.fromNE(obj, struct('binWidthMs', obj.BinWidth));
    if ~isempty(options.groupIds)
        session.groupIds = options.groupIds;
    end
    session.cv = struct('splitRegistry', options.splitRegistry, ...
        'trialIds', options.trialIds, 'outerFoldId', options.outerFoldId);
    session.provenanceStatus = "unverifiedAcquisitionGroups";
    [record, info] = execution.analyzeSessionArea(session, area, cfg, ...
        struct('SessionIndex', 1, 'BaseSeed', options.seed));
    if ~isempty(record.error)
        if isempty(info.identifier)
            info.identifier = 'NeuralEmbedding:Validation';
        end
        error(info.identifier, '%s', record.error);
    end
    cv = record.validation;
    if isempty(options.splitRegistry)
        warning('NeuralEmbedding:Provenance', ...
            'No audited split registry: acquisition overlap is not verified.');
    end
    obj.attachValidation(cv, area, 'Scope', "withinSession");
end
