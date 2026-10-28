function Y = ridgePredict(model, X)
% RIDGEPREDICT Apply stored training centering, scaling, and ridge coefficients.
    Y = [(X-model.mean)./model.scale ones(size(X, 1), 1)]*model.coefficients;
end
