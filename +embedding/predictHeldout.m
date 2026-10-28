function pred = predictHeldout(model, D, p)
% PREDICTHELDOUT Separate leave-one-neuron-out predictions in original row order.
%   pred = embedding.predictHeldout(model,testTrials,options) predicts each
%   retained neuron from all other retained neurons. Test trials are numeric
%   count arrays or cells of nOriginalUnits-by-nBins arrays.
%
%   OPTIONS (scalar struct):
%     Backend        - 'reference' (default), 'faPrecision', 'gpfaMeanOnly'.
%     ReturnVariance - false by default; supported by reference FA/GPFA and
%                      faPrecision. PCA has no fitted Gaussian variance.
%
%   OUTPUT:
%     trials         - cells of nRetainedUnits-by-nBins predictions.
%     unitIds, mask  - fitted identities and original-row retention mask.
%     variance       - optional conditional observation variance, with affine
%                      training scales undone. It is not latent variance.
%     diagnostics    - solver facts; never includes hidden target traces.
%
%   Predictions use transformed count units (sqrt counts or counts), with
%   the fitted centering/scaling undone. They condition on the complete
%   observed trial, so GPFA predictions are retrospective, not causal.
%
%   Example:
%     p = struct('Backend','faPrecision','ReturnVariance',true);
%     predicted = embedding.predictHeldout(faModel,testCounts,p);
%
%   See also embedding.infer, embedding.predictionScore, performance.backends.
    if nargin < 3
        p = struct();
    end
    d = struct('Backend', 'reference', 'ReturnVariance', false);
    assert(isstruct(p) && isscalar(p) && isempty(setdiff(fieldnames(p), fieldnames(d))), ...
        'embedding:PredictionOptions', 'Unknown prediction option.');
    for f = string(fieldnames(d))'
        if ~isfield(p, f)
            p.(f) = d.(f);
        end
    end
    p.Backend = validatestring(p.Backend, {'reference', 'faPrecision', 'gpfaMeanOnly'});
    validateattributes(p.ReturnVariance, {'logical'}, {'scalar'});
    D = datareader.trials(D);
    assert(model.schemaVersion == 2 && size(D{1}, 1) == numel(model.unitMask), 'embedding:Units', ...
        'Input/model schema or rows differ.');
    assert(sum(model.unitMask) >= 2, 'embedding:PredictionUnits', 'At least two retained units required.');
    pred = struct('trials', {cell(numel(D), 1)}, 'unitIds', model.unitIds, 'mask', model.unitMask, ...
        'observationSpace', [model.options.transform ' counts'], 'backend', p.Backend, 'diagnostics', struct());
    if p.ReturnVariance
        pred.variance = cell(numel(D), 1);
    end
    switch p.Backend
        case 'faPrecision'
            assert(strcmp(model.method, 'FA'), 'embedding:Backend', 'faPrecision requires an FA model.');
            [pred.trials, variance, pred.diagnostics] = embedding.internal.scoreHeldoutFA(model, D);
            if p.ReturnVariance
                pred.variance = variance;
            end
        case 'gpfaMeanOnly'
            assert(strcmp(model.method, 'GPFA'), 'embedding:Backend', 'gpfaMeanOnly requires a GPFA model.');
            assert(~p.ReturnVariance, 'embedding:Backend', ...
                'Mean-only inference does not provide covariance; use reference.');
            [pred.trials, pred.diagnostics] = embedding.internal.predictHeldoutGPFA(model, D);
        case 'reference'
            units = find(model.unitMask);
            for k = 1:numel(D)
                pred.trials{k} = zeros(numel(units), size(D{k}, 2));
                if p.ReturnVariance
                    pred.variance{k} = nan(size(pred.trials{k}));
                end
            end
            for j = 1:numel(units)
                observed = true(numel(model.unitMask), 1);
                observed(units(j)) = false;
                out = embedding.infer(model, D, observed);
                for k = 1:numel(D)
                    pred.trials{k}(j, :) = out.prediction{k}(j, :);
                    if p.ReturnVariance
                        assert(~strcmp(model.method, 'PCA'), 'embedding:Variance', ...
                            'PCA has no Gaussian conditional variance.');
                        for time = 1:size(D{k}, 2)
                            V = out.posteriorCovariance{k}(:, :, time);
                            C = model.orthLoadings(j, :);
                            pred.variance{k}(j, time) = (C*V*C'+model.params.R(j, j))*model.scale(j)^2;
                        end
                    end
                end
            end
    end
end
