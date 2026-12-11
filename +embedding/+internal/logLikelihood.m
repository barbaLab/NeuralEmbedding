function ll = logLikelihood(Y, p, method)
% LOGLIKELIHOOD Joint within-trial Gaussian density in native coordinates.
    if strcmp(method, 'GPFA')
        [~, ll] = embedding.GPFA.core_gpfa.exactInferenceWithLL(embedding.internal.sequence({Y}), p, 'getLL', true);
    else
        S = p.C*p.C'+p.R;
        L = chol(S, 'lower');
        E = L\(Y-p.d);
        ll = -.5*(numel(Y)*log(2*pi)+size(Y, 2)*2*sum(log(diag(L)))+sum(E.^2, 'all'));
    end
end
