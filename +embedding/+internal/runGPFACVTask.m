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
        'warnings', strings(0, 1), 'latent', [], 'error', '', 'errorIdentifier', '', ...
        'fitQuality', struct(), 'qualityStatus', "notAssessed", 'qualityReasons', "", ...
        'foldLoadings', struct(), 'qualityRefit', struct());
    if ~isempty(failure)
        r.error = failure.message;
        r.errorIdentifier = failure.identifier;
        return;
    end
    try
        timer = tic;
        quality = qualitySettings(opts);
        if quality.policy.enabled && quality.refit.maxAttempts > 1
            % The fold runs the same quality-gated refit schedule as the
            % full-data fit, so CV validates the procedure actually used.
            [model, refit] = embedding.fitWithQuality(D(trainIdx), method, p, ...
                struct('policy', quality.policy, 'maxAttempts', quality.refit.maxAttempts, ...
                'seedStride', quality.refit.seedStride, ...
                'allowTimescaleFloor', quality.refit.allowTimescaleFloor, ...
                'stopAtFirstPass', quality.refit.stopAtFirstPass));
            r.qualityRefit = rmfield(refit, 'policy');
            assert(~isempty(model), 'embedding:FitRejected', ...
                'Every quality-refit attempt was rejected in this fold.');
            r.seed = model.options.seed;
            r.fitOptions = model.options;
        else
            model = embedding.fit(D(trainIdx), method, p);
        end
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
        if quality.policy.enabled
            if ~isfield(model, 'fitQuality')
                model.fitQuality = embedding.fitQuality(model, D(trainIdx), quality.policy);
            end
            r.fitQuality = rmfield(model.fitQuality, 'examples');
            r.qualityStatus = model.fitQuality.status;
            r.qualityReasons = strjoin(string(model.fitQuality.reasons), ";");
        end
        if isfield(model, 'params') && isfield(model.params, 'C')
            % Lightweight loadings for the full-data agreement check (Q9).
            r.foldLoadings = struct('unitIds', string(model.unitIds(:)), ...
                'scale', model.scale(:), 'C', model.params.C);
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

function quality = qualitySettings(opts)
% qualitySettings Resolved quality options; absent options disable quality.
%   embedding.crossValidateGPFA resolves opts.quality. Direct callers of this
%   internal task without the field keep the behaviour before quality checks.
    quality = struct('policy', embedding.fitQualityPolicy("none"), 'gate', false, ...
        'refit', struct('maxAttempts', 1, 'seedStride', 1000, 'allowTimescaleFloor', false, ...
        'stopAtFirstPass', true));
    if isfield(opts, 'quality') && ~isempty(opts.quality)
        quality = opts.quality;
    end
end
