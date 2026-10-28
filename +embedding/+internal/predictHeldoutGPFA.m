function [prediction, diagnostics] = predictHeldoutGPFA(model, D)
% PREDICTHELDOUTGPFA Exact means; trial-length priors reused within this call.
% No persistent cache, posterior inverse, covariance outputs or observation LL.
    token = performance.recordStage('GPFA mean-only prediction');  %#ok<NASGU>
    Y = embedding.transform(D, model);
    lengths = cellfun(@(x)size(x, 2), Y);
    uniqueLengths = unique(lengths);
    n = size(model.params.C, 1);
    d = size(model.params.C, 2);
    prediction = cell(size(Y));
    for k = 1:numel(Y)
        prediction{k} = zeros(size(Y{k}));
    end
    for T = uniqueLengths(:)'
        indices = find(lengths == T);
        joined = cat(2, Y{indices});
        [~, priorPrecision] = embedding.GPFA.core_gpfa.make_K_big(model.params, T);
        for u = 1:n
            observed = true(n, 1);
            observed(u) = false;
            C = model.params.C(observed, :);
            R = model.params.R(observed, observed);
            weighted = C'*(R\C);
            M = priorPrecision+kron(eye(T), weighted);
            assert(all(isfinite(M), 'all'), 'embedding:NumericalPrediction', 'Nonfinite posterior precision.');
            asymmetry = norm(M-M', 'fro')/max(1, norm(M, 'fro'));
            assert(asymmetry < 1e-10, 'embedding:NumericalPrediction', 'Unexpected posterior asymmetry.');
            L = chol((M+M')/2, 'lower');
            % The hidden row is never included in the right-hand side.
            B = reshape(C'*(R\(joined(observed, :)-model.params.d(observed))), d*T, []);
            states = L'\(L\B);
            for k = 1:numel(indices)
                latent = reshape(states(:, k), d, T);
                trial = indices(k);
                prediction{trial}(u, :) = (model.params.C(u, ...
                    :)*latent+model.params.d(u))*model.scale(u)+model.mean(u);
            end
        end
    end
    diagnostics = struct('distinctTrialLengths', numel(uniqueLengths), 'priorPreparations', numel(uniqueLengths), ...
        'posteriorFactorizations', n*numel(uniqueLengths), 'jointTrialConditioning', true, 'approximation', 'none');
end
