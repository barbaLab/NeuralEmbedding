function score = cvScores(name)
% CVSCORES The cross-validation score table; one row per score.
%   score = embedding.internal.cvScores(name) returns the row NAME;
%   cvScores() returns every row. Each row applies to every method:
%     name          "prediction" or "trialScore"
%     primary       record field used for selection
%     direction     "min" or "max": which mean primary value is best
%     requirements  fit options the score needs (applied to every fold fit)
%     selectable    whether a dimension may be selected with the score
%     evaluate      @(model, train, test, settings) -> evaluation struct
%     comparable    @(detail) -> true when two methods' values of this score
%                   are on one scale (same data, exact density or same loss)
%
%   prediction  masked prediction of target units from the others
%               (embedding.predictUnits); primary MSE in transformed counts.
%   trialScore  held-out log likelihood per observation (embedding.scoreTrials);
%               exact for PPCA, FA and classical GPFA, a plug-in or a bound for
%               some GPFA_* backends, as their score metadata states.
%
%   See also embedding.crossValidate, embedding.predictUnits, embedding.scoreTrials.
    rows = struct( ...
        'name', {"prediction", "trialScore"}, ...
        'primary', {"mse", "perObservation"}, ...
        'direction', {"min", "max"}, ...
        'requirements', {struct(), struct('smoothWidthMs', 0)}, ...
        'selectable', {true, true}, ...
        'evaluate', {@predictionEvaluation, @trialEvaluation}, ...
        'comparable', {@(detail)true, @(detail)detail.isExactLikelihood && ~detail.isVariationalBound});
    score = rows;
    if nargin > 0
        score = rows([rows.name] == string(name));
        assert(isscalar(score), 'embedding:CVScore', 'Unknown CV score "%s".', name);
    end
end

function e = predictionEvaluation(model, train, test, settings)
% predictionEvaluation Masked prediction against the training mean and PSTH.
    targets = "each";
    if isnumeric(settings.targets)
        retained = find(model.unitMask(:));
        nTarget = min(numel(retained)-1, max(1, round(settings.targets*numel(retained))));
        assert(nTarget >= 1, 'embedding:PredictionUnits', 'Masked prediction needs two retained units.');
        stream = RandStream('mt19937ar', 'Seed', settings.seed);
        targets = sort(retained(randperm(stream, numel(retained), nTarget)));
    end
    options = struct('Inference', settings.inference, 'EventBaseline', trainingPSTH(model, train, test), ...
        'Backend', settings.performance.Prediction);
    pred = embedding.predictUnits(model, test, targets, options);
    detail = pred.score;
    detail.predictiveLogDensity = pred.predictiveLogDensity;
    detail.byUnit = pred.byUnit;
    detail.byTrial = pred.byTrial;
    e = struct('name', "prediction_mse", 'primary', pred.score.mse, 'mse', pred.score.mse, ...
        'r2Constant', pred.score.r2Constant, 'r2Event', pred.score.r2Event, ...
        'nUnits', pred.nTargetUnits, 'logDensity', pred.predictiveLogDensity.perObservation, ...
        'detail', detail, 'targetUnitIdx', pred.targetUnitIdx, ...
        'inferenceType', pred.inferenceType, 'isPredictiveScore', true);
end

function e = trialEvaluation(model, ~, test, settings)
% trialEvaluation Held-out log likelihood of all test units.
    s = embedding.scoreTrials(model, test, [], struct('Inference', settings.inference));
    e = struct('name', s.name, 'primary', s.perObservation, 'mse', NaN, 'r2Constant', NaN, ...
        'r2Event', NaN, 'nUnits', s.nObservedUnits, 'logDensity', s.perObservation, ...
        'detail', s, 'targetUnitIdx', [], 'inferenceType', "posterior-from-all-test-units", ...
        'isPredictiveScore', false);
end

function psth = trainingPSTH(model, train, test)
% trainingPSTH Training-trial mean per bin of transformed retained counts.
%   Empty unless every training and test trial has the same length.
    lengths = cellfun(@(x)size(x, 2), [train(:); test(:)]);
    psth = [];
    if any(lengths ~= lengths(1))
        return
    end
    a = cellfun(@(x)double(x(model.unitMask, :)), train, 'UniformOutput', false);
    if strcmp(model.options.transform, 'sqrt')
        a = cellfun(@sqrt, a, 'UniformOutput', false);
    end
    psth = mean(cat(3, a{:}), 3);
end
