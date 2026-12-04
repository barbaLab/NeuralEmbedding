function r = cvTask(task, failure)
% CVTASK One cross-validation fold: fit on training trials, evaluate the test trials.
%   r = embedding.internal.cvTask(task) runs one (dimension, fold) task of
%   embedding.crossValidate for any method: fit (optionally quality-gated
%   refits, embedding.fitWithQuality) -> fitAcceptance -> fitQuality ->
%   score or latent inference. Test trials never reach fitting or
%   preprocessing. r = cvTask(task, failure) returns the record of a task
%   that did not run. Every method returns the same record fields.
%
%   TASK follows execution.runGPFATasks: counts (all trials), method,
%   fitOptions (dimension and seed set) and parameters with stage,
%   outerFold, fold, trainIdx, testIdx, trialIds, settings and prepared
%   (a training-only embedding.internal.prepareFold cache, or []).
%
%   See also embedding.crossValidate, embedding.internal.cvScores.
    if nargin < 2
        failure = [];
    end
    q = task.parameters;
    s = q.settings;
    p = task.fitOptions;
    r = struct('method', string(task.method), 'stage', string(q.stage), 'outerFold', q.outerFold, ...
        'fold', q.fold, 'dimension', p.dimension, 'trainTrialIdx', q.trainIdx(:), ...
        'testTrialIdx', q.testIdx(:), 'trainTrialIds', q.trialIds(q.trainIdx), ...
        'testTrialIds', q.trialIds(q.testIdx), 'seed', p.seed, 'fitOptions', p, ...
        'fitStatus', "failed", 'inferenceStatus', "not run", 'fitConverged', false, ...
        'fitAccepted', false, 'fitAcceptance', struct(), 'fitQuality', struct(), ...
        'qualityStatus', "notAssessed", 'qualityReasons', "", 'qualityRefit', struct(), ...
        'scoreName', "", 'score', NaN, 'mse', NaN, 'r2Constant', NaN, 'r2Event', NaN, ...
        'nUnits', NaN, 'logDensity', NaN, 'scoreDetail', struct(), 'targetUnitIdx', [], ...
        'inferenceType', "", 'isPredictiveScore', false, 'latent', [], 'foldLoadings', struct(), ...
        'model', [], 'device', "", 'precision', "", 'warnings', strings(0, 1), ...
        'error', "", 'errorIdentifier', "");
    if ~isempty(failure)
        r.error = string(failure.message);
        r.errorIdentifier = string(failure.identifier);
        return
    end
    train = task.counts(q.trainIdx);
    test = task.counts(q.testIdx);
    quality = s.quality;
    try
        fitFunction = @(counts, method, options)fitCandidate(q.prepared, counts, method, options, s.performance);
        if quality.policy.enabled && quality.refit.maxAttempts > 1
            % The fold runs the quality-gated refit schedule of the full-data
            % fit, so CV validates the procedure actually used.
            [model, refit] = embedding.fitWithQuality(train, task.method, p, ...
                struct('policy', quality.policy, 'maxAttempts', quality.refit.maxAttempts, ...
                'seedStride', quality.refit.seedStride, ...
                'allowTimescaleFloor', quality.refit.allowTimescaleFloor, ...
                'stopAtFirstPass', quality.refit.stopAtFirstPass, 'fitFunction', fitFunction));
            r.qualityRefit = rmfield(refit, 'policy');
            assert(~isempty(model), 'embedding:FitRejected', 'Every quality-refit attempt was rejected in this fold.');
            r.seed = model.options.seed;
            r.fitOptions = model.options;
        else
            model = fitFunction(train, task.method, p);
        end
        r.fitStatus = "ok";
        r.fitConverged = logical(model.fitDiagnostics.converged);
        r.fitAcceptance = embedding.fitAcceptance(model);
        r.fitAccepted = r.fitAcceptance.accepted;
        if ~r.fitAccepted
            r.fitStatus = "rejected";
            r.errorIdentifier = "embedding:FitRejected";
            r.error = string(r.fitAcceptance.reason);
            return
        end
        if quality.policy.enabled
            if ~isfield(model, 'fitQuality')
                model.fitQuality = embedding.fitQuality(model, train, quality.policy);
            end
            % The verdict only: the record stays deterministic (no timestamp).
            r.fitQuality = rmfield(model.fitQuality, intersect(fieldnames(model.fitQuality), {'examples', 'createdUTC'}));
            r.qualityStatus = string(model.fitQuality.status);
            if r.qualityStatus == "notAssessed" && any(model.fitQuality.reasons == "method_without_noise_model")
                r.qualityStatus = "notApplicable";
            end
            r.qualityReasons = strjoin(string(model.fitQuality.reasons), ";");
        end
        if isfield(model, 'params') && isfield(model.params, 'C')
            % Lightweight loadings for the full-data agreement check (cvGate).
            r.foldLoadings = struct('unitIds', string(model.unitIds(:)), ...
                'scale', model.scale(:), 'C', model.params.C);
        end
        if isfield(model, 'backendInfo') && isfield(model.backendInfo, 'device')
            r.device = string(model.backendInfo.device);
            r.precision = string(model.backendInfo.precision);
            r.warnings = string(model.backendInfo.warnings(:));
        end
        if s.keepModel
            r.model = model;
        end
    catch ex
        r.error = string(ex.message);
        r.errorIdentifier = string(ex.identifier);
        return
    end
    try
        inferOptions = struct('Inference', s.inference);
        if s.evaluation == "latentInference" || s.keepLatents
            r.latent = embedding.infer(model, test, [], [], inferOptions).latent;
            r.inferenceType = "posterior-from-all-test-units";
        end
        if s.evaluation == "score"
            row = embedding.internal.cvScores(s.score);
            settings = struct('targets', s.targets, 'seed', p.seed, 'inference', s.inference, ...
                'performance', s.performance);
            e = row.evaluate(model, train, test, settings);
            assert(isfinite(e.primary), 'embedding:NonfiniteCVScore', 'A fold returned a nonfinite score.');
            r.scoreName = e.name;
            r.score = e.primary;
            r.mse = e.mse;
            r.r2Constant = e.r2Constant;
            r.r2Event = e.r2Event;
            r.nUnits = e.nUnits;
            r.logDensity = e.logDensity;
            r.scoreDetail = e.detail;
            r.targetUnitIdx = e.targetUnitIdx;
            r.inferenceType = e.inferenceType;
            r.isPredictiveScore = e.isPredictiveScore;
        end
        r.inferenceStatus = "ok";
    catch ex
        r.inferenceStatus = "failed";
        r.error = string(ex.message);
        r.errorIdentifier = string(ex.identifier);
    end
end

function model = fitCandidate(prepared, counts, method, p, backends)
% fitCandidate Reuse the fold's training-only preparation when it matches P.
    if ~isempty(prepared) && ~isfield(prepared, 'PreparationError')
        q = embedding.options(p);
        if isempty(q.unitIds)
            q.unitIds = prepared.model.inputUnitIds;
        end
        if isequaln(embedding.internal.preparationParameters(q), prepared.parameters)
            model = embedding.internal.fitPrepared(prepared, method, p, backends);
            return
        end
    elseif ~isempty(prepared)
        error(prepared.Identifier, '%s', prepared.PreparationError);
    end
    model = embedding.fit(counts, method, p, backends);
end
