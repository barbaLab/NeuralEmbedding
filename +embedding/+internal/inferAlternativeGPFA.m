function out = inferAlternativeGPFA(model, D, observedUnits, forceInference)
% INFERALTERNATIVEGPFA Frozen-parameter inference for the optional GPFA backends.
%   OBSERVEDUNITS is an original-row logical mask; masked rows never enter
%   inference. Every backend reuses the fitted population model unchanged.
%   bGPFA replays its stored trajectories only for identical ordered training
%   counts, unless FORCEINFERENCE requests test-time latent optimization.
    if nargin < 4
        forceInference = false;
    end
    lengths = embedding.internal.gpfaTrialContract(D, model.method);
    obs = observedUnits(model.unitMask);
    if strcmp(model.method, 'GPFA_MGPLVM')
        if ~forceInference && all(observedUnits) && ...
                strcmp(performance.hash(D), model.trainingInputHash)
            out = model.trainingResult;
            return
        end
        assert(isfield(model, 'backendState') && isfield(model.backendState, 'qMu'), ...
            'embedding:UnsupportedInference', ...
            'This bGPFA model predates saved generative state; refit it to infer unseen trials.');
        Y = embedding.transform(D, model);
        % Unobserved rows are zeroed here and excluded from the objective upstream.
        for kk = 1:numel(Y)
            Y{kk}(~obs, :) = 0;
        end
        state = model.backendState;
        state.observed = obs;
        raw = embedding.internal.gpfaPython(Y, model.options, 'mgplvm', 'infer', state);
        out = embedding.internal.gpfaResult(model, raw, lengths, observedUnits);
        % The upstream quantity is a variational bound, kept in out.inference.elbo.
        out.observedLogLikelihood = NaN;
        return
    end
    Y = embedding.transform(D, model);
    if strcmp(model.method, 'GPFA_BLOCKINV')
        state = model.backendState;
        state.C = model.params.C(obs, :);
        state.R = model.params.R(obs, obs);
        state.d = model.params.d(obs);
        % Keep the full-model coordinate system when masking observations.
        state.orthLoadings = model.orthLoadings;
        state.orthTransform = model.orthTransform;
        YY = cellfun(@(y)y(obs, :), Y, 'UniformOutput', false);
        raw = embedding.internal.gpfaPython(YY, model.options, 'blockinv', 'infer', state);
    else
        raw = embedding.internal.frequencyGPFA(Y, model.options, model.backendState, obs, model.orthTransform);
    end
    out = embedding.internal.gpfaResult(model, raw, lengths, observedUnits);
end

