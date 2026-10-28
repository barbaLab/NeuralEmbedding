function score = predictiveLogDensity(model, D, observedUnits)
%PREDICTIVELOGDENSITY Joint within-trial conditional Gaussian density.
%
%   DESCRIPTION
%       Compute log p(hidden transformed counts | observed transformed
%       counts) for each trial, including temporal covariance for GPFA.
%       The affine scale Jacobian is undone; the result is in natural
%       units, not Poisson bits.
%
%   INPUTS:
%       model           — fitted model from embedding.fit (FA or GPFA)
%       D               — cell array of count trials
%       observedUnits   — logical mask of observed units (original row indices)
%
%   OUTPUTS:
%       score — struct with fields:
%           byTrial           — per-trial log-density
%           sum               — total log-density
%           definition        — 'jointWithinTrialConditionalDensity'
%           observationSpace  — description of output space
%           targets           — held-out unit IDs
%
%   USAGE:
%       score = predictiveLogDensity(model, D, observedUnits);

perfScope=performance.recordStage('embedding.predictiveLogDensity'); %#ok<NASGU>
    D         = datareader.trials(D);

    assert(ismember(string(model.method), ["FA", "GPFA"]), ...
        'embedding:Density', 'Predictive density is supported for FA and GPFA.');

    assert(islogical(observedUnits) && numel(observedUnits) == numel(model.unitMask), ...
        'embedding:Mask', 'Invalid observed-unit mask.');

    obs    = observedUnits(model.unitMask);
    hidden = ~obs;
    assert(any(obs) && any(hidden), ...
        'embedding:Mask', 'Need both observed and held-out retained neurons.');

    Y = embedding.transform(D, model);
    ll = zeros(numel(D), 1);

    for j = 1:numel(D)
        fullLL = logLikelihood(Y{j}, model.params, model.method);

        p = model.params;
        p.C = p.C(obs, :);
        p.d = p.d(obs);
        p.R = p.R(obs, obs);

        observedLL = logLikelihood(Y{j}(obs, :), p, model.method);
        ll(j) = fullLL - observedLL - size(Y{j}, 2) * sum(log(model.scale(hidden)));
    end

    score = struct(...
        'byTrial'        , ll, ...
        'sum'            , sum(ll), ...
        'definition'     , 'jointWithinTrialConditionalDensity', ...
        'observationSpace', [model.options.transform, ' counts'], ...
        'targets'        , model.unitIds(hidden));
end


% ---------------------------------------------------------------------------
% Local helper: compute log-likelihood under FA or GPFA
% ---------------------------------------------------------------------------

function ll = logLikelihood(Y, p, method)
%LOGLIKELIHOOD Compute log-likelihood of data under a Gaussian model.

    if strcmp(method, 'GPFA')
        [~, ll] = embedding.GPFA.core_gpfa.exactInferenceWithLL(...
            embedding.sequence({Y}), p, 'getLL', true);
    else
        S = p.C * p.C' + p.R;
        L = chol(S, 'lower');
        E = L \ (Y - p.d);
        ll = -0.5 * (numel(Y) * log(2 * pi) + ...
                     size(Y, 2) * 2 * sum(log(diag(L))) + ...
                     sum(E.^2, 'all'));
    end
end
