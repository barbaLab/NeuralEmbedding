function out = crossValidateGPFA(D, method, dims, opts)
% CROSSVALIDATEGPFA Leakage-safe whole-trial CV for the GPFA family.
%   out = embedding.crossValidateGPFA(counts, method, dims, opts) fits each
%   candidate dimension on the training trials of every fold only (training-
%   only preprocessing included), then evaluates the held-out trials under the
%   frozen model. method is GPFA, GPFA_BLOCKINV, GPFA_MGPLVM or GPFA_FREQUENCY.
%
%   opts.mode (default 'trialScore'):
%     trialScore      held-out trial score (embedding.scoreTrials); primary
%                     value is its per-observation score. Select a dimension
%                     within one backend only: scores of different model
%                     families are not on a common scale.
%     leaveUnitOut    infer from observed units only and predict a seeded
%                     target subset (embedding.predictUnits); primary value is
%                     R2 against the training mean. A predictive score.
%     latentInference infer held-out latents from all test units. This is
%                     out-of-sample inference, not a predictive score.
%   Other fields: folds (5), seed (1), foldMode ('blocked'|'random'), groupIds,
%   outerFoldId (explicit per-trial fold IDs), trialIds, fitOptions,
%   targetFraction (.2, leaveUnitOut), inference (bGPFA overrides), keepLatents.
%   quality (struct): fit-quality gating of every fold, see below.
%   execution (struct): execution.gpfaOptions, including ExecutionMode='cohort',
%   PythonExecutable, GPUDevices, MaxFitsPerGPU and CheckpointDirectory.
%   Parallelize folds OR independent sessions; nested process pools are rejected.
%
%   Folds, targets and seeds are shared by all candidate dimensions. A failed
%   fit or evaluation stays in out.summary and out.byDimension; a dimension
%   with any failed fold is never selected. out.selectedDimension is the
%   candidate with the highest mean primary value among fully successful ones
%   (ties: smaller dimension), or NaN. Every fit must pass fitAcceptance and
%   every fold must have a finite score before a dimension can be selected.
%
%   Fit quality. opts.quality has fields policy (name or struct for
%   embedding.fitQualityPolicy, default "default-v1"), gate (default
%   policy.gateCV) and refit (default policy.refit). Every accepted fold fit
%   is judged by embedding.fitQuality; with refit.maxAttempts > 1 each fold
%   runs embedding.fitWithQuality, the same procedure as the full-data fit.
%   With gate true, a dimension is selectable only if every fold passes
%   quality (out.byDimension.nQualityPass). Flagged folds are still scored
%   and reported. policy "none" reproduces the behaviour before quality
%   checks. Use embedding.cvGate to decide whether a full-data fit of a given
%   rank may be analysed in light of this CV.
%
%   See also embedding.scoreTrials, embedding.predictUnits, embedding.folds.
    narginchk(3, 4);
    if nargin < 4
        opts = struct();
    end
    known = struct('mode', 'trialScore', 'folds', 5, 'seed', 1, 'foldMode', 'blocked', ...
        'groupIds', [], 'outerFoldId', [], 'trialIds', strings(0, 1), 'fitOptions', struct(), ...
        'targetFraction', .2, 'inference', struct(), 'keepLatents', false, 'execution', struct(), ...
        'quality', struct());
    assert(isstruct(opts) && isscalar(opts) && isempty(setdiff(fieldnames(opts), fieldnames(known))), ...
        'embedding:CVOptions', 'Unknown crossValidateGPFA option.');
    for f = string(fieldnames(known))'
        if ~isfield(opts, f)
            opts.(f) = known.(f);
        end
    end
    opts.mode = validatestring(opts.mode, {'trialScore', 'leaveUnitOut', 'latentInference'});
    validateattributes(opts.folds, {'numeric'}, {'scalar', 'integer', '>=', 2});
    validateattributes(opts.seed, {'numeric'}, {'scalar', 'integer', 'nonnegative', '<=', 2^32-1});
    validateattributes(opts.targetFraction, {'numeric'}, {'scalar', '>', 0, '<', 1});
    validateattributes(opts.keepLatents, {'logical'}, {'scalar'});
    opts.foldMode = validatestring(opts.foldMode, {'blocked', 'random'});
    opts.quality = resolveQuality(opts.quality);
    method = upper(string(method));
    assert(isscalar(method) && ismember(method, ["GPFA", "GPFA_BLOCKINV", "GPFA_MGPLVM", "GPFA_FREQUENCY"]), ...
        'embedding:Method', 'Choose GPFA, GPFA_BLOCKINV, GPFA_MGPLVM or GPFA_FREQUENCY.');
    validateattributes(dims, {'numeric'}, {'vector', 'integer', 'positive', 'finite'});
    dims = unique(dims(:)');
    D = datareader.trials(D);
    nTrials = numel(D);
    trialIds = string(opts.trialIds(:));
    if isempty(trialIds)
        trialIds = string((1:nTrials)');
    end
    assert(numel(trialIds) == nTrials, 'embedding:CVOptions', 'One trial ID per trial is required.');
    baseOptions = embedding.options(opts.fitOptions);

    if isempty(opts.outerFoldId)
        outer = embedding.folds(nTrials, opts.folds, opts.seed, opts.foldMode, opts.groupIds);
    else
        outer = opts.outerFoldId(:);
        assert(numel(outer) == nTrials && all(ismember(outer, 1:opts.folds)) && ...
            numel(unique(outer)) == opts.folds, 'embedding:Folds', 'Invalid outer fold IDs.');
    end

    records = cell(numel(dims), opts.folds);
    tasks = repmat(struct('id', "", 'kind', 'fold', 'method', method, 'counts', [], ...
        'fitOptions', baseOptions, 'parameters', struct()), numel(records), 1);
    scientificOptions = rmfield(opts, 'execution');
    for job = 1:numel(records)
        [kk, ff] = ind2sub(size(records), job);
        tasks(job).id = "dimension-"+dims(kk)+"-fold-"+ff;
        tasks(job).counts = D;
        tasks(job).fitOptions.dimension = dims(kk);
        tasks(job).parameters = struct('dimensionIndex', kk, 'fold', ff, 'outer', outer, ...
            'trialIds', trialIds, 'options', scientificOptions);
    end
    executionRun = execution.runGPFATasks(tasks, opts.execution);
    for job = 1:numel(records)
        record = executionRun.records{job};
        if isempty(record)
            failure = struct('identifier', 'execution:GPFANotRun', 'message', 'Task was not run.');
            records{job} = embedding.internal.runGPFACVTask(tasks(job), failure);
        elseif isempty(record.value)
            records{job} = embedding.internal.runGPFACVTask(tasks(job), record.error);
        else
            records{job} = record.value;
            if strcmp(record.status, 'failed') && strlength(string(records{job}.error)) == 0
                records{job}.inferenceStatus = "failed";
                records{job}.error = record.error.message;
                records{job}.errorIdentifier = record.error.identifier;
            end
        end
    end

    rows = cell(numel(records), 1);
    for ii = 1:numel(records)
        r = records{ii};
        rows{ii} = table(method, string(opts.mode), r.dimension, r.fold, r.fitStatus, r.inferenceStatus, ...
            r.fitConverged, r.fitAccepted, r.primaryName, r.primary, r.mse, r.r2Constant, r.fitSeconds, ...
            r.evaluateSeconds, string(r.error), string(r.qualityStatus), string(r.qualityReasons), ...
            'VariableNames', {'method', 'mode', 'dimension', 'fold', ...
            'fitStatus', 'inferenceStatus', 'fitConverged', 'fitAccepted', 'primaryName', 'primary', 'mse', ...
            'r2Constant', 'fitSeconds', 'evaluateSeconds', 'error', 'qualityStatus', 'qualityReasons'});
    end
    summary = vertcat(rows{:});
    byDimension = dimensionSummary(summary, dims, opts.folds);
    scored = ismember(opts.mode, {'trialScore', 'leaveUnitOut'});
    selected = NaN;
    rule = "none: latentInference is not a scored mode";
    if scored
        rule = "highest mean primary value with every fit accepted and every fold finite; ties choose the smaller dimension";
        if opts.quality.gate
            rule = rule + "; every fold must pass fit quality (policy " + opts.quality.policy.name + ")";
        end
        selected = embedding.internal.selectGPFADimension(byDimension, opts.folds, opts.quality.gate);
        byDimension.selected = byDimension.dimension == selected;
    else
        byDimension.selected = false(height(byDimension), 1);
    end
    out = struct('method', method, 'mode', string(opts.mode), 'candidateDimensions', dims, ...
        'outerFoldId', outer, 'folds', {records}, 'summary', summary, 'byDimension', byDimension, ...
        'selectedDimension', selected, 'selectionRule', rule, 'options', opts, ...
        'scoreDefinition', firstScoreDefinition(records), 'execution', executionRun, ...
        'quality', opts.quality);
end

function T = dimensionSummary(summary, dims, nFolds)
% dimensionSummary One row per candidate dimension; failures stay visible.
    nDims = numel(dims);
    nFailed = zeros(nDims, 1);
    nScored = zeros(nDims, 1);
    meanPrimary = nan(nDims, 1);
    sdPrimary = nan(nDims, 1);
    nConverged = zeros(nDims, 1);
    nAccepted = zeros(nDims, 1);
    nQualityPass = zeros(nDims, 1);
    nQualityFlag = zeros(nDims, 1);
    for kk = 1:nDims
        rows = summary(summary.dimension == dims(kk), :);
        ok = rows.fitStatus == "ok" & rows.inferenceStatus == "ok" & rows.fitAccepted;
        nFailed(kk) = nnz(~ok);
        nConverged(kk) = nnz(rows.fitConverged);
        nAccepted(kk) = nnz(rows.fitAccepted);
        nQualityPass(kk) = nnz(rows.fitAccepted & rows.qualityStatus == "pass");
        nQualityFlag(kk) = nnz(rows.fitAccepted & rows.qualityStatus == "flag");
        finite = ok & isfinite(rows.primary);
        nScored(kk) = nnz(finite);
        if any(finite)
            meanPrimary(kk) = mean(rows.primary(finite));
            sdPrimary(kk) = std(rows.primary(finite));
        end
    end
    T = table(dims(:), repmat(nFolds, nDims, 1), nFailed, nScored, nConverged, nAccepted, meanPrimary, sdPrimary, ...
        nQualityPass, nQualityFlag, ...
        'VariableNames', {'dimension', 'nFolds', 'nFailed', 'nScored', 'nFitConverged', 'nFitAccepted', ...
        'meanPrimary', 'sdPrimary', 'nQualityPass', 'nQualityFlag'});
end

function definition = firstScoreDefinition(records)
% firstScoreDefinition Backend score semantics from the first successful scored fold.
    definition = struct();
    for ii = 1:numel(records)
        r = records{ii};
        if ~isempty(r.score)
            definition = struct('name', r.score.name, 'isExactLikelihood', r.score.isExactLikelihood, ...
                'isVariationalBound', r.score.isVariationalBound, ...
                'backendDefinition', r.score.backendDefinition, 'normalization', r.score.normalization);
            return
        end
    end
end

function quality = resolveQuality(spec)
% resolveQuality Explicit quality settings shared by every fold task.
    assert(isstruct(spec) && isscalar(spec), 'embedding:CVOptions', 'quality must be a scalar struct.');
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
