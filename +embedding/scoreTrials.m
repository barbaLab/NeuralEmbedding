function s = scoreTrials(model, D, observedUnits, options)
% SCORETRIALS Held-out trial score under a frozen fitted model.
%   s = embedding.scoreTrials(model, testTrials) scores unseen whole trials
%   without refitting. observedUnits (optional original-row logical mask)
%   restricts the likelihood to those units; options is the embedding.infer
%   options struct (GPFA_* models; Inference overrides bGPFA settings).
%
%   The score identifies its own semantics; isExactLikelihood and
%   isVariationalBound decide whether two methods' scores are comparable.
%   Prepared-observation space means the model's transformed,
%   training-centred and training-scaled counts, which must be unsmoothed.
%     PCA                  exact log likelihood of the observed rows under the
%                          probabilistic PCA of the fitted subspace (PPCA,
%                          Tipping & Bishop 1999; model.ppca).
%     FA                   exact log likelihood of the observed rows.
%     GPFA, GPFA_BLOCKINV  exact marginal log likelihood of the observed rows.
%     GPFA_FREQUENCY       exact classical-GPFA marginal log likelihood at the
%                          posterior-mean parameters (plug-in; not the frequency
%                          model's own bound, ignores loading uncertainty).
%     GPFA_MGPLVM          Monte-Carlo variational bound (ELBO) after optimizing
%                          only the test latent posterior; the loading-posterior
%                          KL, a training term, is excluded.
%
%   s.value is the total over trials, bins and observed units; perObservation
%   divides by the number of scalar observations. Fields: name, higherIsBetter,
%   normalization, isExactLikelihood, isVariationalBound, backendDefinition.
%
%   See also embedding.infer, embedding.predictUnits.
    narginchk(2, 4);
    if nargin < 3 || isempty(observedUnits)
        observedUnits = true(numel(model.unitMask), 1);
    end
    if nargin < 4
        options = struct();
    end
    method = string(model.method);
    assert(model.options.smoothWidthMs == 0, 'embedding:UnsupportedScore', ...
        'A held-out likelihood needs unsmoothed observations (smoothWidthMs = 0).');
    D = datareader.trials(D);
    if startsWith(method, 'GPFA_')
        options.ForceInference = true;
        out = embedding.infer(model, D, observedUnits, [], options);
    else
        % embedding.infer validates the options of every backend.
        out = embedding.infer(model, D, observedUnits, [], options);
    end
    obs = observedUnits(:);
    obs = obs(model.unitMask);
    switch method
        case {"PCA", "FA"}
            value = staticLogLikelihood(model, embedding.transform(D, model), obs);
            exact = true;
            bound = false;
            if method == "PCA"
                name = "heldout_ppca_log_likelihood";
                definition = "PPCA likelihood of the PCA subspace: exact log N(y; d, W*W'+s2*I) of the observed rows.";
            else
                name = "heldout_marginal_log_likelihood";
                definition = "Exact log N(y; d, C*C'+R) of the observed rows under the fitted FA.";
            end
        case "GPFA"
            value = out.observedLogLikelihood;
            name = "heldout_marginal_log_likelihood";
            exact = true;
            bound = false;
            definition = "Exact marginal log likelihood of the observed rows under the fitted classical GPFA.";
        case "GPFA_BLOCKINV"
            value = out.observedLogLikelihood;
            name = "heldout_marginal_log_likelihood";
            exact = true;
            bound = false;
            definition = "Upstream BlockInverseGPFA score: exact marginal log likelihood of the observed rows.";
        case "GPFA_FREQUENCY"
            value = embedding.internal.frequencyPluginScore(model, embedding.transform(D, model), obs);
            name = "heldout_plugin_marginal_log_likelihood";
            exact = false;
            bound = false;
            definition = ['Exact classical-GPFA marginal log likelihood at the frequency model''s ' ...
                'posterior-mean parameters; ignores loading uncertainty and the circular-GP approximation.'];
        case "GPFA_MGPLVM"
            value = out.inference.elbo;
            name = "heldout_variational_elbo";
            exact = false;
            bound = true;
            definition = ['Monte-Carlo ELBO of the observed rows with generative parameters frozen and ' ...
                'only the test latent posterior optimized; excludes the loading-posterior KL.'];
    end
    assert(isfinite(value), 'embedding:NumericalScore', 'The held-out score is not finite.');
    nBins = sum(cellfun(@(x)size(x, 2), D));
    nScalars = nBins*nnz(obs);
    s = struct('value', value, 'name', name, 'higherIsBetter', true, ...
        'normalization', "total over trials, bins and observed units", ...
        'isExactLikelihood', exact, 'isVariationalBound', bound, ...
        'backendDefinition', string(definition), 'method', method, ...
        'perBin', value/nBins, 'perObservation', value/nScalars, ...
        'nTrials', numel(D), 'nBins', nBins, 'nObservedUnits', nnz(obs), ...
        'observationSpace', "prepared counts (transformed, training-centred and scaled)");
end

function value = staticLogLikelihood(model, Y, obs)
% staticLogLikelihood Sum over trials and bins of log N(y_O; d_O, C_O*C_O'+R_OO).
    C = model.params.C(obs, :);
    S = C*C'+model.params.R(obs, obs);
    L = chol((S+S')/2, 'lower');
    logDet = 2*sum(log(diag(L)));
    value = 0;
    for k = 1:numel(Y)
        z = L\(Y{k}(obs, :)-model.params.d(obs));
        value = value-0.5*(numel(z)*log(2*pi)+size(z, 2)*logDet+sum(z.^2, 'all'));
    end
end
