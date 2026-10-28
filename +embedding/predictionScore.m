function s = predictionScore(model, train, test, predictionOptions)
%PREDICTIONSCORE Leave-one-neuron-out prediction on unseen whole trials.
%
%   DESCRIPTION
%       Evaluate how well a model trained on a subset of neurons can
%       predict held-out neurons on unseen trials. Scores are computed on
%       UNSMOOTHED transformed count targets for every method, including
%       PCA.
%
%   INPUTS:
%       model   — fitted model from embedding.fit
%       train   — cell array of training trials
%       test    — cell array of test trials
%
%   OUTPUTS:
%       s — struct with fields:
%           sse             — total sum of squared errors
%           n               — total number of evaluated samples
%           mse             — mean squared error
%           constantSSE     — SSE against a constant (mean) baseline
%           eventSSE        — SSE against an event (peristimulus) baseline
%           r2Constant      — R-squared against constant baseline (NaN if undefined)
%           r2Event         — R-squared against event baseline (NaN if undefined)
%           nUnits          — number of held-out units
%           byTrial         — table of per-trial SSE and baseline SSE
%           byUnit          — table of per-unit SSE and baseline SSE
%
%   USAGE:
%       s = predictionScore(model, train, test);

perfScope=performance.recordStage('embedding.predictionScore'); %#ok<NASGU>
    if nargin<4, predictionOptions=struct(); end
    train = datareader.trials(train);
    test  = datareader.trials(test);

    assert(sum(model.unitMask) >= 2, ...
        'embedding:PredictionUnits', ...
        'Masked prediction needs at least two nonconstant units.');

    assert(size(train{1}, 1) == numel(model.unitMask) && ...
           size(test{1}, 1) == numel(model.unitMask), ...
        'embedding:Units', 'Prediction rows must agree with the fitted model.');

    % --- Prepare target and baseline data ---
    target = cellfun(@(x) x(model.unitMask, :), test, 'UniformOutput', false);
    baseTrain = cellfun(@(x) x(model.unitMask, :), train, 'UniformOutput', false);

    if strcmp(model.options.transform, 'sqrt')
        target = cellfun(@sqrt, target, 'UniformOutput', false);
        baseTrain = cellfun(@sqrt, baseTrain, 'UniformOutput', false);
    end

    mu = mean(cat(2, baseTrain{:}), 2);

    sameLength = numel(unique(cellfun(@(x) size(x, 2), [train; test]))) == 1;
    if sameLength
        psth = mean(cat(3, baseTrain{:}), 3);
    else
        psth = [];
    end

    % --- Accumulators ---
    units = find(model.unitMask);
    sse     = 0;
    constSSE = 0;
    eventSSE = 0;
    count   = 0;
    trialSSE  = zeros(numel(test), 1);
    trialBase = trialSSE;
    trialEvent = trialSSE;
    trialN    = trialSSE;
    unitSSE   = zeros(numel(units), 1);
    unitBase  = unitSSE;
    unitN     = unitSSE;

    predictions=embedding.predictHeldout(model,test,predictionOptions);

    % --- Leave-one-neuron-out loop ---
    for j = 1:numel(units)

        for t = 1:numel(test)
            actual = target{t}(j, :);
            e = sum((actual - predictions.trials{t}(j, :)).^2);
            b = sum((actual - mu(j)).^2);

            sse     = sse + e;
            constSSE = constSSE + b;

            trialSSE(t)  = trialSSE(t)  + e;
            trialBase(t) = trialBase(t) + b;
            trialN(t)    = trialN(t)    + numel(actual);

            unitSSE(j)  = unitSSE(j)  + e;
            unitBase(j) = unitBase(j) + b;
            unitN(j)    = unitN(j)    + numel(actual);

            if sameLength
                e = sum((actual - psth(j, :)).^2);
                eventSSE = eventSSE + e;
                trialEvent(t) = trialEvent(t) + e;
            end

            count = count + numel(actual);
        end
    end

    % --- Assemble output ---
    s = struct(...
        'sse'         , sse, ...
        'n'           , count, ...
        'mse'         , sse / count, ...
        'constantSSE' , constSSE, ...
        'eventSSE'    , eventSSE, ...
        'r2Constant'  , NaN, ...
        'r2Event'     , NaN, ...
        'nUnits'      , numel(units));

    if constSSE > 0
        s.r2Constant = 1 - sse / constSSE;
    end
    if sameLength && eventSSE > 0
        s.r2Event = 1 - sse / eventSSE;
    else
        s.eventSSE = NaN;
    end
    if ~sameLength
        trialEvent(:) = NaN;
    end

    s.byTrial = table(...
        (1:numel(test))', ...
        trialSSE, ...
        trialBase, ...
        trialEvent, ...
        trialN, ...
        'VariableNames', {'TrialIndex', 'SSE', 'ConstantBaselineSSE', ...
                         'EventBaselineSSE', 'NEvaluated'});

    s.byUnit = table(...
        model.unitIds, ...
        unitSSE, ...
        unitBase, ...
        unitN, ...
        'VariableNames', {'UnitID', 'SSE', 'ConstantBaselineSSE', 'NEvaluated'});
end
