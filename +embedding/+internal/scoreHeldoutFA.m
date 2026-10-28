function [prediction, variance, diagnostics] = scoreHeldoutFA(model, D)
% SCOREHELDOUTFA Exact Gaussian conditionals with explicitly zero self-weights.
    token = performance.recordStage('FA bulk prediction');  %#ok<NASGU>
    C = model.params.C;
    R = model.params.R;
    assert(isequal(R, diag(diag(R))), 'embedding:Covariance', ...
        'Bulk FA requires the fitted diagonal observation-noise model.');
    S = C*C'+R;
    L = chol(S, 'lower');
    precision = L'\(L\eye(size(S)));
    asymmetry = norm(precision-precision', 'fro')/max(1, norm(precision, 'fro'));
    assert(asymmetry <= 1e-10, 'embedding:NumericalPrediction', 'Unexpected precision asymmetry.');
    precision = (precision+precision')/2;
    diagonal = diag(precision);
    assert(all(diagonal > 0) && all(isfinite(precision), 'all'), 'embedding:NumericalPrediction', ...
        'Invalid precision.');
    W = -precision./diagonal;
    W(1:size(W, 1)+1:end) = 0;
    Y = embedding.transform(D, model);
    prediction = cell(size(Y));
    variance = cell(size(Y));
    for k = 1:numel(Y)
        native = model.params.d+W*(Y{k}-model.params.d);
        prediction{k} = native.*model.scale+model.mean;
        variance{k} = repmat(model.scale.^2./diagonal, 1, size(Y{k}, 2));
    end
    diagnostics = struct('precisionAsymmetry', asymmetry, 'selfWeightsExactlyZero', all(diag(W) == 0), ...
        'definition', 'Separate leave-one-neuron-out Gaussian conditionals; diagonal fitted noise');
end
