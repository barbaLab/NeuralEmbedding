function pred = predictUnits(model, D, targetUnits, options)
% PREDICTUNITS Predict target units of unseen trials from the other units.
%   pred = embedding.predictUnits(model, testTrials, targetUnits) predicts
%   each group of target units from the complementary retained units only,
%   with the frozen fitted model (masked prediction / co-smoothing). Target
%   activity never enters the prediction of its own group.
%
%   targetUnits sets the mask configuration:
%     logical mask or row indices  one group, predicted jointly
%     cell of row-index vectors    disjoint groups, each from its complement
%     "each"                       every retained unit is its own group
%                                  (leave-one-neuron-out)
%   Targets are original rows and must be retained by the model.
%
%   options (scalar struct):
%     Inference     overrides of the bGPFA infer*/scoreMcSamples settings.
%     LogDensity    true (default) adds the predictive log density where it is
%                   defined, summed over groups: log p(all) - log p(observed).
%     EventBaseline retained-units-by-bins training PSTH in transformed count
%                   units; adds eventSSE and r2Event (equal trial lengths).
%     Backend       'reference' (default) or 'optimized'. 'optimized' uses
%                   mean-only conditioning for classical GPFA one-unit groups;
%                   it never changes the estimand.
%
%   Every method conditions with its own model:
%     PCA, FA       exact Gaussian conditional E[y_T | y_O] under C*C'+R
%                   (PCA: probabilistic PCA, R = s2*I; Tipping & Bishop 1999)
%     GPFA family   latent posterior from observed units, then C*x+d
%
%   pred.trials / pred.actual are nTarget-by-bins cells in transformed count
%   units (sqrt counts if transform='sqrt'), rows in targetUnitIdx order.
%   pred.score holds SSE, MSE, R2 against the training mean (model.mean) and,
%   with EventBaseline, against the training PSTH. pred.byUnit and
%   pred.byTrial split the same sums.
%
%   See also embedding.infer, embedding.scoreTrials, embedding.crossValidate.
    narginchk(3, 4);
    if nargin < 4
        options = struct();
    end
    known = struct('Inference', struct(), 'LogDensity', true, 'EventBaseline', [], ...
        'Backend', 'reference');
    assert(isstruct(options) && isscalar(options) && ...
        isempty(setdiff(fieldnames(options), fieldnames(known))), ...
        'embedding:PredictionOptions', 'Unknown prediction option.');
    for f = string(fieldnames(known))'
        if ~isfield(options, f)
            options.(f) = known.(f);
        end
    end
    validateattributes(options.LogDensity, {'logical'}, {'scalar'});
    options.Backend = validatestring(options.Backend, {'reference', 'optimized'});
    method = string(model.method);
    D = datareader.trials(D);
    nUnits = numel(model.unitMask);
    assert(size(D{1}, 1) == nUnits, 'embedding:Units', 'Prediction rows must agree with the fitted model.');
    retained = find(model.unitMask(:));
    groups = targetGroups(targetUnits, model.unitMask);
    targetIdx = sort(vertcat(groups{:}));
    [~, inRetained] = ismember(targetIdx, retained);

    nTrials = numel(D);
    predicted = cell(nTrials, 1);
    for k = 1:nTrials
        predicted{k} = zeros(numel(targetIdx), size(D{k}, 2));
    end
    density = struct('available', false, 'value', NaN, 'perObservation', NaN, ...
        'definition', "not defined for this backend");
    latent = {};
    inference = struct();
    [conditioned, allLL, definition] = conditioner(model, D, options);
    value = 0;
    for g = 1:numel(groups)
        observed = true(nUnits, 1);
        observed(groups{g}) = false;
        assert(any(observed & model.unitMask(:)), 'embedding:PredictionUnits', ...
            'At least one retained unit must stay observed.');
        [prediction, observedLL, info] = conditioned(observed);
        [~, rows] = ismember(groups{g}, targetIdx);
        [~, fromRetained] = ismember(groups{g}, retained);
        for k = 1:nTrials
            predicted{k}(rows, :) = prediction{k}(fromRetained, :);
        end
        value = value+allLL-observedLL;
        if isscalar(groups)
            latent = info.latent;
            inference = info.inference;
        end
    end

    actual = cell(nTrials, 1);
    for k = 1:nTrials
        counts = double(D{k}(targetIdx, :));
        if strcmp(model.options.transform, 'sqrt')
            counts = sqrt(counts);
        end
        actual{k} = counts;
    end
    [score, byUnit, byTrial] = scoreSums(actual, predicted, model.mean(inRetained), ...
        options.EventBaseline, inRetained);
    byUnit = addvars(byUnit, string(model.unitIds(inRetained)), 'Before', 1, 'NewVariableNames', 'UnitID');
    if options.LogDensity && isfinite(value)
        density = struct('available', true, 'value', value, ...
            'perObservation', value/score.n, 'definition', definition);
    end
    pred = struct('trials', {predicted}, 'actual', {actual}, 'latent', {latent}, ...
        'targetUnitIds', string(model.unitIds(inRetained)), ...
        'observedUnitIdx', setdiff(retained, targetIdx), 'targetUnitIdx', targetIdx, ...
        'targetGroups', {groups}, 'nObservedUnits', numel(retained)-max(cellfun(@numel, groups)), ...
        'nTargetUnits', numel(targetIdx), 'isPredictiveScore', true, ...
        'inferenceType', "posterior-from-observed-units-only", ...
        'score', score, 'byUnit', byUnit, 'byTrial', byTrial, 'predictiveLogDensity', density, ...
        'observationSpace', [model.options.transform ' counts'], 'method', method, ...
        'inference', inference);
end

function groups = targetGroups(targetUnits, unitMask)
% targetGroups Disjoint groups of original target rows, all retained.
    nUnits = numel(unitMask);
    if (isstring(targetUnits) || ischar(targetUnits)) && strcmpi(targetUnits, "each")
        groups = num2cell(find(unitMask(:)));
    elseif iscell(targetUnits)
        groups = cellfun(@(g)unique(g(:)), targetUnits(:), 'UniformOutput', false);
    elseif islogical(targetUnits)
        assert(numel(targetUnits) == nUnits, 'embedding:Mask', 'targetUnits must cover every original row.');
        groups = {find(targetUnits(:))};
    else
        groups = {unique(targetUnits(:))};
    end
    rows = vertcat(groups{:});
    assert(~isempty(rows) && all(cellfun(@(g)~isempty(g), groups)), 'embedding:PredictionUnits', ...
        'Target groups must be nonempty.');
    validateattributes(rows, {'numeric'}, {'integer', 'positive', '<=', nUnits});
    assert(numel(unique(rows)) == numel(rows) && all(unitMask(rows)), 'embedding:PredictionUnits', ...
        'Target groups must be disjoint and retained by the fitted model.');
end

function [conditioned, allLL, definition] = conditioner(model, D, options)
% conditioner One closure per backend: observed mask -> retained-unit predictions.
%   allLL is log p(all retained units) where the backend defines it, else NaN.
    method = string(model.method);
    assert(startsWith(method, "GPFA_") || isempty(fieldnames(options.Inference)), ...
        'embedding:InferOptions', 'Inference options apply only to the GPFA_* backends.');
    switch method
        case {"PCA", "FA"}
            Y = embedding.transform(D, model);
            S = model.params.C*model.params.C'+model.params.R;
            S = (S+S')/2;
            L = chol(S, 'lower');
            precision = L'\(L\eye(size(S)));
            precision = (precision+precision')/2;
            allLL = gaussianLogDensity(Y, model.params.d, S);
            definition = "exact Gaussian log p(all units) - log p(observed units)";
            conditioned = @(observed)staticConditional(model, Y, observed, precision, S);
        case "GPFA"
            allLL = embedding.infer(model, D).observedLogLikelihood;
            definition = "exact log p(all units) - log p(observed units)";
            meanOnly = strcmp(options.Backend, 'optimized');
            conditioned = @(observed)gpfaConditional(model, D, observed, meanOnly);
        otherwise
            inferOptions = struct('Inference', options.Inference, 'ForceInference', true);
            allLL = NaN;
            definition = "not defined for this backend";
            if method == "GPFA_BLOCKINV"
                allLL = embedding.infer(model, D, [], [], inferOptions).observedLogLikelihood;
                definition = "exact log p(all units) - log p(observed units)";
            elseif method == "GPFA_FREQUENCY"
                Y = embedding.transform(D, model);
                allLL = embedding.internal.frequencyPluginScore(model, Y, true(sum(model.unitMask), 1));
                definition = "plug-in log p(all units) - log p(observed units) at posterior-mean parameters";
            end
            conditioned = @(observed)alternativeConditional(model, D, observed, inferOptions);
    end
end

function [prediction, observedLL, info] = staticConditional(model, Y, observed, precision, S)
% staticConditional E[y_T | y_O] = d_T - P_TT^{-1} P_TO (y_O - d_O), P = S^{-1}.
    obs = observed(model.unitMask);
    hidden = ~obs;
    d = model.params.d;
    weights = -precision(hidden, hidden)\precision(hidden, obs);
    prediction = cell(size(Y));
    for k = 1:numel(Y)
        native = Y{k};
        native(hidden, :) = d(hidden)+weights*(Y{k}(obs, :)-d(obs));
        native(obs, :) = Y{k}(obs, :);
        prediction{k} = native.*model.scale+model.mean;
    end
    YO = cellfun(@(y)y(obs, :), Y, 'UniformOutput', false);
    observedLL = gaussianLogDensity(YO, d(obs), S(obs, obs));
    info = struct('latent', {{}}, 'inference', struct());
end

function [prediction, observedLL, info] = gpfaConditional(model, D, observed, meanOnly)
% gpfaConditional Classical GPFA posterior from observed rows; optional mean-only path.
    obs = observed(model.unitMask);
    if meanOnly && nnz(~obs) == 1
        prediction = meanOnlyPrediction(model, D, find(~obs));
        observedLL = NaN;
        info = struct('latent', {{}}, 'inference', struct());
        return
    end
    out = embedding.infer(model, D, observed);
    prediction = out.prediction;
    observedLL = out.observedLogLikelihood;
    info = struct('latent', {out.latent}, 'inference', struct());
end

function [prediction, observedLL, info] = alternativeConditional(model, D, observed, inferOptions)
% alternativeConditional GPFA_* posterior from observed rows only.
    out = embedding.infer(model, D, observed, [], inferOptions);
    prediction = out.prediction;
    observedLL = NaN;
    switch string(model.method)
        case "GPFA_BLOCKINV"
            observedLL = out.observedLogLikelihood;
        case "GPFA_FREQUENCY"
            Y = embedding.transform(D, model);
            observedLL = embedding.internal.frequencyPluginScore(model, Y, observed(model.unitMask));
    end
    info = struct('latent', {out.latent}, 'inference', struct());
    if isfield(out, 'inference')
        info.inference = out.inference;
    end
end

function prediction = meanOnlyPrediction(model, D, u)
% meanOnlyPrediction Exact posterior mean of hidden retained row U, no covariance.
    Y = embedding.transform(D, model);
    lengths = cellfun(@(x)size(x, 2), Y);
    n = size(model.params.C, 1);
    d = size(model.params.C, 2);
    observed = true(n, 1);
    observed(u) = false;
    C = model.params.C(observed, :);
    R = model.params.R(observed, observed);
    weighted = C'*(R\C);
    prediction = cell(size(Y));
    for T = unique(lengths(:))'
        indices = find(lengths == T);
        joined = cat(2, Y{indices});
        [~, priorPrecision] = embedding.GPFA.core_gpfa.make_K_big(model.params, T);
        M = priorPrecision+kron(eye(T), weighted);
        assert(all(isfinite(M), 'all'), 'embedding:NumericalPrediction', 'Nonfinite posterior precision.');
        L = chol((M+M')/2, 'lower');
        % The hidden row is never included in the right-hand side.
        B = reshape(C'*(R\(joined(observed, :)-model.params.d(observed))), d*T, []);
        states = L'\(L\B);
        for k = 1:numel(indices)
            trial = indices(k);
            native = model.params.C*reshape(states(:, k), d, T)+model.params.d;
            prediction{trial} = native.*model.scale+model.mean;
        end
    end
end

function value = gaussianLogDensity(Y, mu, S)
% gaussianLogDensity Sum over trials and bins of log N(y; mu, S).
    L = chol(S, 'lower');
    logDet = 2*sum(log(diag(L)));
    value = 0;
    for k = 1:numel(Y)
        z = L\(Y{k}-mu);
        value = value-0.5*(numel(z)*log(2*pi)+size(z, 2)*logDet+sum(z.^2, 'all'));
    end
end

function [score, byUnit, byTrial] = scoreSums(actual, predicted, baseline, psth, inRetained)
% scoreSums SSE against the prediction, the training mean and the training PSTH.
    nTrials = numel(actual);
    nTarget = numel(baseline);
    unitSse = zeros(nTarget, 1);
    unitBase = unitSse;
    unitEvent = unitSse;
    unitN = unitSse;
    trialSse = zeros(nTrials, 1);
    trialBase = trialSse;
    trialEvent = trialSse;
    trialN = trialSse;
    useEvent = ~isempty(psth);
    for k = 1:nTrials
        e = sum((actual{k}-predicted{k}).^2, 2);
        b = sum((actual{k}-baseline).^2, 2);
        unitSse = unitSse+e;
        unitBase = unitBase+b;
        unitN = unitN+size(actual{k}, 2);
        trialSse(k) = sum(e);
        trialBase(k) = sum(b);
        trialN(k) = numel(actual{k});
        if useEvent
            assert(size(psth, 2) == size(actual{k}, 2), 'embedding:EventBaseline', ...
                'The event baseline needs equal trial lengths.');
            v = sum((actual{k}-psth(inRetained, :)).^2, 2);
            unitEvent = unitEvent+v;
            trialEvent(k) = sum(v);
        end
    end
    sse = sum(unitSse);
    constantSse = sum(unitBase);
    n = sum(unitN);
    score = struct('sse', sse, 'n', n, 'mse', sse/n, 'constantSSE', constantSse, ...
        'eventSSE', NaN, 'r2Constant', NaN, 'r2Event', NaN, 'nUnits', nTarget, ...
        'baseline', "training mean of transformed counts");
    if constantSse > 0
        score.r2Constant = 1-sse/constantSse;
    end
    if useEvent
        score.eventSSE = sum(unitEvent);
        if score.eventSSE > 0
            score.r2Event = 1-sse/score.eventSSE;
        end
    else
        unitEvent(:) = NaN;
        trialEvent(:) = NaN;
    end
    unitR2 = nan(nTarget, 1);
    defined = unitBase > 0;
    unitR2(defined) = 1-unitSse(defined)./unitBase(defined);
    byUnit = table(unitSse, unitBase, unitEvent, unitN, unitR2, ...
        'VariableNames', {'SSE', 'ConstantSSE', 'EventSSE', 'NEvaluated', 'R2Constant'});
    byTrial = table((1:nTrials)', trialSse, trialBase, trialEvent, trialN, ...
        'VariableNames', {'TrialIndex', 'SSE', 'ConstantSSE', 'EventSSE', 'NEvaluated'});
end
