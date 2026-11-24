function r = runGPFACVTask(task, failure)
% RUNGPFACVTASK One fold with unchanged partitions, seeds and held-out contracts.
    if nargin < 2, failure = []; end
    q = task.parameters;
    r = runFold(task.counts, task.method, task.fitOptions.dimension, q.dimensionIndex, ...
        q.fold, q.outer, q.trialIds, task.fitOptions, q.options, failure);
end
function r = runFold(D, method, dimension, dimIdx, fold, outer, trialIds, baseOptions, opts, failure)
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
        'fitAccepted', false, 'fitAcceptance', struct(), ...
        'primaryName', "", 'primary', NaN, 'mse', NaN, 'r2Constant', NaN, ...
        'fitSeconds', NaN, 'evaluateSeconds', NaN, 'score', [], 'prediction', [], ...
        'inferenceType', "", 'isOutOfSampleInference', false, 'isPredictiveScore', false, ...
        'observedUnitIdx', [], 'targetUnitIdx', [], 'device', "", 'precision', "", ...
        'warnings', strings(0, 1), 'latent', [], 'error', '', 'errorIdentifier', '');
    if ~isempty(failure)
        r.error = failure.message;
        r.errorIdentifier = failure.identifier;
        return;
    end
    try
        timer = tic;
        model = embedding.fit(D(trainIdx), method, p);
        r.fitSeconds = toc(timer);
        r.fitStatus = "ok";
        r.fitConverged = logical(model.fitDiagnostics.converged);
        r.fitAcceptance = embedding.fitAcceptance(model);
        r.fitAccepted = r.fitAcceptance.accepted;
        if ~r.fitAccepted
            r.fitStatus = "rejected";
            r.errorIdentifier = 'embedding:FitRejected';
            r.error = char(r.fitAcceptance.reason);
            return;
        end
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
        if ~strcmp(opts.mode, 'latentInference')
            assert(isfinite(r.primary), 'embedding:NonfiniteCVScore', 'A fold returned a nonfinite primary score.');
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

