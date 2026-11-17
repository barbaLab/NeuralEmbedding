function pred = predictUnits(model, D, targetUnits, options)
% PREDICTUNITS Predict target units of unseen trials from the other units.
%   pred = embedding.predictUnits(model, testTrials, targetUnits) infers the
%   latent posterior of each test trial from the complementary observed units
%   only, then predicts the target units with the frozen fitted model
%   (leave-unit-out / co-smoothing). Target activity never enters inference.
%
%   targetUnits is an original-row logical mask or a vector of row indices; all
%   targets must be units retained by the model. options (scalar struct):
%     Inference   - overrides of the bGPFA infer*/scoreMcSamples settings.
%     LogDensity  - true (default) adds the predictive log density where it is
%                   defined: log p(all units) - log p(observed units).
%
%   pred.trials / pred.actual are nTarget-by-bins cells in transformed count
%   units (sqrt counts if transform='sqrt'). pred.score holds SSE, MSE and R2
%   against the training-mean baseline. Records: observedUnitIdx,
%   targetUnitIdx (original rows), nObservedUnits, nTargetUnits,
%   isPredictiveScore=true, inferenceType.
%
%   Predictive log density is exact for GPFA_BLOCKINV, plug-in for
%   GPFA_FREQUENCY, and unavailable (NaN) for GPFA_MGPLVM, in prepared-
%   observation space (see embedding.scoreTrials).
%
%   See also embedding.infer, embedding.scoreTrials, embedding.predictHeldout.
    narginchk(3, 4);
    if nargin < 4
        options = struct();
    end
    known = struct('Inference', struct(), 'LogDensity', true);
    assert(isstruct(options) && isscalar(options) && ...
        isempty(setdiff(fieldnames(options), fieldnames(known))), ...
        'embedding:PredictionOptions', 'Unknown prediction option.');
    for f = string(fieldnames(known))'
        if ~isfield(options, f)
            options.(f) = known.(f);
        end
    end
    validateattributes(options.LogDensity, {'logical'}, {'scalar'});
    method = string(model.method);
    assert(ismember(method, ["GPFA", "GPFA_BLOCKINV", "GPFA_FREQUENCY", "GPFA_MGPLVM"]), ...
        'embedding:UnsupportedPrediction', 'Unit prediction is defined for the GPFA family only.');
    D = datareader.trials(D);
    nUnits = numel(model.unitMask);
    if islogical(targetUnits)
        assert(numel(targetUnits) == nUnits, 'embedding:Mask', 'targetUnits must cover every original row.');
        targetIdx = find(targetUnits(:));
    else
        validateattributes(targetUnits, {'numeric'}, {'vector', 'integer', 'positive', '<=', nUnits});
        targetIdx = unique(targetUnits(:));
    end
    assert(~isempty(targetIdx) && all(model.unitMask(targetIdx)), 'embedding:PredictionUnits', ...
        'Targets must be nonempty and retained by the fitted model.');
    observed = true(nUnits, 1);
    observed(targetIdx) = false;
    observedIdx = find(observed & model.unitMask(:));
    assert(~isempty(observedIdx), 'embedding:PredictionUnits', 'At least one retained unit must stay observed.');

    inferOptions = struct('Inference', options.Inference);
    if startsWith(method, 'GPFA_')
        inferOptions.ForceInference = true;
        out = embedding.infer(model, D, observed, [], inferOptions);
    else
        assert(isempty(fieldnames(options.Inference)), 'embedding:InferOptions', ...
            'Inference options apply only to the GPFA_* backends.');
        out = embedding.infer(model, D, observed);
    end

    retained = find(model.unitMask(:));
    [~, inRetained] = ismember(targetIdx, retained);
    nTrials = numel(D);
    predicted = cell(nTrials, 1);
    actual = cell(nTrials, 1);
    for k = 1:nTrials
        predicted{k} = out.prediction{k}(inRetained, :);
        counts = double(D{k}(targetIdx, :));
        if strcmp(model.options.transform, 'sqrt')
            counts = sqrt(counts);
        end
        actual{k} = counts;
    end
    baseline = model.mean(inRetained);
    unitSse = zeros(numel(targetIdx), 1);
    unitBase = unitSse;
    nBins = 0;
    for k = 1:nTrials
        unitSse = unitSse+sum((actual{k}-predicted{k}).^2, 2);
        unitBase = unitBase+sum((actual{k}-baseline).^2, 2);
        nBins = nBins+size(actual{k}, 2);
    end
    sse = sum(unitSse);
    constantSse = sum(unitBase);
    nScalars = nBins*numel(targetIdx);
    score = struct('sse', sse, 'mse', sse/nScalars, 'constantSSE', constantSse, ...
        'r2Constant', NaN, 'n', nScalars, 'baseline', "training mean of transformed counts");
    if constantSse > 0
        score.r2Constant = 1-sse/constantSse;
    end
    unitR2 = nan(size(unitSse));
    defined = unitBase > 0;
    unitR2(defined) = 1-unitSse(defined)./unitBase(defined);
    byUnit = table(string(model.unitIds(inRetained)), unitSse, unitBase, unitR2, ...
        'VariableNames', {'UnitID', 'SSE', 'ConstantSSE', 'R2Constant'});

    density = struct('available', false, 'value', NaN, 'perObservation', NaN, ...
        'definition', "not defined for this backend");
    if options.LogDensity && ismember(method, ["GPFA", "GPFA_BLOCKINV", "GPFA_FREQUENCY"])
        switch method
            case "GPFA_FREQUENCY"
                Y = embedding.transform(D, model);
                allLL = embedding.internal.frequencyPluginScore(model, Y, true(numel(retained), 1));
                observedLL = embedding.internal.frequencyPluginScore(model, Y, observed(retained));
                definition = "plug-in log p(all units) - log p(observed units) at posterior-mean parameters";
            otherwise
                everything = embedding.infer(model, D);
                allLL = everything.observedLogLikelihood;
                observedLL = out.observedLogLikelihood;
                definition = "exact log p(all units) - log p(observed units)";
        end
        density = struct('available', true, 'value', allLL-observedLL, ...
            'perObservation', (allLL-observedLL)/nScalars, 'definition', definition);
    end
    inference = struct();
    if isfield(out, 'inference')
        inference = out.inference;
    end
    pred = struct('trials', {predicted}, 'actual', {actual}, 'latent', {out.latent}, ...
        'targetUnitIds', string(model.unitIds(inRetained)), ...
        'observedUnitIdx', observedIdx, 'targetUnitIdx', targetIdx, ...
        'nObservedUnits', numel(observedIdx), 'nTargetUnits', numel(targetIdx), ...
        'isPredictiveScore', true, 'inferenceType', "posterior-from-observed-units-only", ...
        'score', score, 'byUnit', byUnit, 'predictiveLogDensity', density, ...
        'observationSpace', string(out.observationSpace), 'method', method, ...
        'inference', inference);
end
