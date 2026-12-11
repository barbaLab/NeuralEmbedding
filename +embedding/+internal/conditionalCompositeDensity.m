function out = conditionalCompositeDensity(model, D, p)
% CONDITIONALCOMPOSITEDENSITY Separate held-out-neuron joint-trial log densities.
%   out = embedding.internal.conditionalCompositeDensity(model,test,options) supports
%   FA and GPFA. Backend='reference' calls the independent single-mask API;
%   Backend='bulk' transforms once and computes each full trial LL once.
%
%   out.byTrialUnitLogDensity is trials-by-retained-units in fitted unit order;
%   byTrial, byUnit and sum aggregate these conditional scores. Affine scale
%   Jacobians are included in transformed count units. GPFA keeps temporal
%   covariance across each complete trial; bins are not scored independently.
%
%   The sum over targets is a conditional composite, not a joint probability
%   density across target neurons. It is not Poisson information in bits.
%
%   See also embedding.predictiveLogDensity, metrics.compute.cvPrediction.
    if nargin < 3
        p = struct();
    end
    d = struct('Backend', 'reference');
    assert(isstruct(p) && isscalar(p) && isempty(setdiff(fieldnames(p), fieldnames(d))), ...
        'embedding:DensityOptions', 'Unknown density option.');
    if ~isfield(p, 'Backend')
        p.Backend = d.Backend;
    end
    p.Backend = validatestring(p.Backend, {'reference', 'bulk'});
    assert(ismember(string(model.method), ["FA", "GPFA"]), 'embedding:Density', 'FA/GPFA model required.');
    D = datareader.trials(D);
    assert(size(D{1}, 1) == numel(model.unitMask), 'embedding:Units', 'Model rows differ.');
    units = find(model.unitMask);
    assert(numel(units) >= 2, 'embedding:Mask', 'At least two retained units required.');
    ll = zeros(numel(D), numel(units));
    if strcmp(p.Backend, 'reference')
        for u = 1:numel(units)
            observed = true(numel(model.unitMask), 1);
            observed(units(u)) = false;
            r = embedding.predictiveLogDensity(model, D, observed);
            ll(:, u) = r.byTrial;
        end
    else
        Y = embedding.transform(D, model);
        fullLL = zeros(numel(D), 1);
        for k = 1:numel(D)
            fullLL(k) = logLikelihood(Y{k}, model.params, model.method);
        end
        for u = 1:numel(units)
            observed = true(numel(units), 1);
            observed(u) = false;
            pars = model.params;
            pars.C = pars.C(observed, :);
            pars.d = pars.d(observed);
            pars.R = pars.R(observed, observed);
            for k = 1:numel(D)
                marginal = logLikelihood(Y{k}(observed, :), pars, model.method);
                ll(k, u) = fullLL(k)-marginal-size(Y{k}, 2)*log(model.scale(u));
            end
        end
    end
    out = struct('byTrialUnitLogDensity', ll, 'byTrial', sum(ll, 2), 'byUnit', sum(ll, 1)', ...
        'sum', sum(sum(ll, 1)), 'unitIds', model.unitIds, ...
        'definition', 'Sum of leave-one-neuron-out joint-trial conditional log densities; not a joint density across target neurons.', ...
        'observationSpace', [model.options.transform ' counts'], 'backend', p.Backend);
end

function ll = logLikelihood(Y, p, method)
% logLikelihood Joint within-trial Gaussian density in native coordinates.
    if strcmp(method, 'GPFA')
        [~, ll] = embedding.GPFA.core_gpfa.exactInferenceWithLL(embedding.internal.sequence({Y}), p, 'getLL', true);
    else
        S = p.C*p.C'+p.R;
        L = chol(S, 'lower');
        E = L\(Y-p.d);
        ll = -.5*(numel(Y)*log(2*pi)+size(Y, 2)*2*sum(log(diag(L)))+sum(E.^2, 'all'));
    end
end
