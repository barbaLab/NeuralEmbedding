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
%
%   Folds, targets and seeds are shared by all candidate dimensions. A failed
%   fit or evaluation stays in out.summary and out.byDimension; a dimension
%   with any failed fold is never selected. out.selectedDimension is the
%   candidate with the highest mean primary value among fully successful ones
%   (ties: smaller dimension), or NaN. Convergence is reported, not required.
%
%   See also embedding.scoreTrials, embedding.predictUnits, embedding.folds.
    narginchk(3, 4);
    if nargin < 4
        opts = struct();
    end
    known = struct('mode', 'trialScore', 'folds', 5, 'seed', 1, 'foldMode', 'blocked', ...
        'groupIds', [], 'outerFoldId', [], 'trialIds', strings(0, 1), 'fitOptions', struct(), ...
        'targetFraction', .2, 'inference', struct(), 'keepLatents', false);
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
    for kk = 1:numel(dims)
        for ff = 1:opts.folds
            records{kk, ff} = runFold(D, method, dims(kk), kk, ff, outer, trialIds, baseOptions, opts);
        end
    end

    rows = cell(numel(records), 1);
    for ii = 1:numel(records)
        r = records{ii};
        rows{ii} = table(method, string(opts.mode), r.dimension, r.fold, r.fitStatus, r.inferenceStatus, ...
            r.fitConverged, r.primaryName, r.primary, r.mse, r.r2Constant, r.fitSeconds, ...
            r.evaluateSeconds, string(r.error), 'VariableNames', {'method', 'mode', 'dimension', 'fold', ...
            'fitStatus', 'inferenceStatus', 'fitConverged', 'primaryName', 'primary', 'mse', ...
            'r2Constant', 'fitSeconds', 'evaluateSeconds', 'error'});
    end
    summary = vertcat(rows{:});
    byDimension = dimensionSummary(summary, dims, opts.folds);
    scored = ismember(opts.mode, {'trialScore', 'leaveUnitOut'});
    selected = NaN;
    rule = "none: latentInference is not a scored mode";
    if scored
        rule = "highest mean primary value among dimensions with no failed fold; ties choose the smaller dimension";
        eligible = byDimension.nFailed == 0 & isfinite(byDimension.meanPrimary);
        if any(eligible)
            pool = byDimension(eligible, :);
            [~, best] = max(pool.meanPrimary);
            selected = pool.dimension(best);
        end
        byDimension.selected = byDimension.dimension == selected;
    else
        byDimension.selected = false(height(byDimension), 1);
    end
    out = struct('method', method, 'mode', string(opts.mode), 'candidateDimensions', dims, ...
        'outerFoldId', outer, 'folds', {records}, 'summary', summary, 'byDimension', byDimension, ...
        'selectedDimension', selected, 'selectionRule', rule, 'options', opts, ...
        'scoreDefinition', firstScoreDefinition(records));
end

function r = runFold(D, method, dimension, dimIdx, fold, outer, trialIds, baseOptions, opts)
% runFold Fit on one fold's training trials, then evaluate its held-out trials.
    trainIdx = find(outer ~= fold);
    testIdx = find(outer == fold);
    p = baseOptions;
    p.dimension = dimension;
    p.seed = opts.seed+100*dimIdx+fold;
    p.smoothWidthMs = 0; % GPFA-family models require unsmoothed counts.
    r = struct('method', method, 'mode', string(opts.mode), 'dimension', dimension, 'fold', fold, ...
        'trainTrialIdx', trainIdx, 'testTrialIdx', testIdx, 'trainTrialIds', trialIds(trainIdx), ...
        'testTrialIds', trialIds(testIdx), 'seed', p.seed, 'fitOptions', p, ...
        'fitStatus', "failed", 'inferenceStatus', "not run", 'fitConverged', false, ...
        'primaryName', "", 'primary', NaN, 'mse', NaN, 'r2Constant', NaN, ...
        'fitSeconds', NaN, 'evaluateSeconds', NaN, 'score', [], 'prediction', [], ...
        'inferenceType', "", 'isOutOfSampleInference', false, 'isPredictiveScore', false, ...
        'observedUnitIdx', [], 'targetUnitIdx', [], 'device', "", 'precision', "", ...
        'warnings', strings(0, 1), 'latent', [], 'error', '', 'errorIdentifier', '');
    try
        timer = tic;
        model = embedding.fit(D(trainIdx), method, p);
        r.fitSeconds = toc(timer);
        r.fitStatus = "ok";
        r.fitConverged = logical(model.fitDiagnostics.converged);
        if isfield(model, 'backendInfo') && isfield(model.backendInfo, 'device')
            r.device = string(model.backendInfo.device);
            r.precision = string(model.backendInfo.precision);
            r.warnings = string(model.backendInfo.warnings(:));
        end
    catch ex
        r.error = ex.message;
        r.errorIdentifier = ex.identifier;
        return
    end
    try
        timer = tic;
        switch opts.mode
            case 'trialScore'
                score = embedding.scoreTrials(model, D(testIdx), [], inferenceArguments(method, opts));
                r.score = score;
                r.primaryName = score.name;
                r.primary = score.perObservation;
                r.inferenceType = "posterior-from-all-test-units";
                r.isOutOfSampleInference = true;
            case 'leaveUnitOut'
                targets = chooseTargets(model, opts, fold);
                prediction = embedding.predictUnits(model, D(testIdx), targets, ...
                    struct('Inference', opts.inference, 'LogDensity', true));
                r.prediction = rmfield(prediction, {'trials', 'actual', 'latent'});
                r.primaryName = "r2Constant";
                r.primary = prediction.score.r2Constant;
                r.mse = prediction.score.mse;
                r.r2Constant = prediction.score.r2Constant;
                r.inferenceType = prediction.inferenceType;
                r.isOutOfSampleInference = true;
                r.isPredictiveScore = prediction.isPredictiveScore;
                r.observedUnitIdx = prediction.observedUnitIdx;
                r.targetUnitIdx = prediction.targetUnitIdx;
            case 'latentInference'
                inferred = embedding.infer(model, D(testIdx), [], [], inferenceArguments(method, opts));
                r.latent = inferred.latent;
                r.inferenceType = "posterior-from-all-test-units";
                r.isOutOfSampleInference = true;
        end
        r.evaluateSeconds = toc(timer);
        r.inferenceStatus = "ok";
        if opts.keepLatents && isempty(r.latent) && strcmp(opts.mode, 'trialScore')
            r.latent = embedding.infer(model, D(testIdx), [], [], inferenceArguments(method, opts)).latent;
        end
    catch ex
        r.inferenceStatus = "failed";
        r.error = ex.message;
        r.errorIdentifier = ex.identifier;
    end
end

function targets = chooseTargets(model, opts, fold)
% chooseTargets Seeded target units among retained rows; shared by all dimensions of a fold.
    retained = find(model.unitMask(:));
    nTarget = min(numel(retained)-1, max(1, round(opts.targetFraction*numel(retained))));
    assert(nTarget >= 1, 'embedding:PredictionUnits', 'Leave-unit-out needs at least two retained units.');
    stream = RandStream('mt19937ar', 'Seed', opts.seed+fold);
    targets = sort(retained(randperm(stream, numel(retained), nTarget)));
end

function arguments = inferenceArguments(method, opts)
% inferenceArguments Options struct for embedding.infer; classical GPFA takes none.
    if method == "GPFA"
        arguments = struct();
    else
        arguments = struct('Inference', opts.inference);
    end
end

function T = dimensionSummary(summary, dims, nFolds)
% dimensionSummary One row per candidate dimension; failures stay visible.
    nDims = numel(dims);
    nFailed = zeros(nDims, 1);
    nScored = zeros(nDims, 1);
    meanPrimary = nan(nDims, 1);
    sdPrimary = nan(nDims, 1);
    nConverged = zeros(nDims, 1);
    for kk = 1:nDims
        rows = summary(summary.dimension == dims(kk), :);
        ok = rows.fitStatus == "ok" & rows.inferenceStatus == "ok";
        nFailed(kk) = nnz(~ok);
        nConverged(kk) = nnz(rows.fitConverged);
        finite = ok & isfinite(rows.primary);
        nScored(kk) = nnz(finite);
        if any(finite)
            meanPrimary(kk) = mean(rows.primary(finite));
            sdPrimary(kk) = std(rows.primary(finite));
        end
    end
    T = table(dims(:), repmat(nFolds, nDims, 1), nFailed, nScored, nConverged, meanPrimary, sdPrimary, ...
        'VariableNames', {'dimension', 'nFolds', 'nFailed', 'nScored', 'nFitConverged', ...
        'meanPrimary', 'sdPrimary'});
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
