function Y = ridgePredict(model,X)
Y=[(X-model.mean)./model.scale ones(size(X,1),1)]*model.coefficients;
end
