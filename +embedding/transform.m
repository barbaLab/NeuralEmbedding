function Y = transform(D, model, smooth)
%TRANSFORM Apply only the preprocessing learned from training counts.
if nargin<3, smooth=true; end
Y=cell(size(D));
for k=1:numel(D)
    a=double(D{k}(model.unitMask,:));
    if strcmp(model.options.transform,'sqrt'), a=sqrt(a); end
    a=(a-model.mean)./model.scale;
    if smooth && model.options.smoothWidthMs>0
        sigma=model.options.smoothWidthMs/model.options.binWidthMs;
        x=-ceil(3*sigma):ceil(3*sigma);
        h=exp(-0.5*(x/sigma).^2); h=h/sum(h);
        a=conv2(a,h,'same')./conv(ones(1,size(a,2)),h,'same');
    end
    Y{k}=a;
end
end
