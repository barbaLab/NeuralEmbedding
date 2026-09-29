function s = predictionScore(model, train, test)
%PREDICTIONSCORE Leave-one-neuron-out prediction on unseen whole trials.
% Score UNSMOOTHED transformed count targets for every method, including PCA.
train=embedding.trials(train); test=embedding.trials(test);
assert(sum(model.unitMask)>=2,'embedding:PredictionUnits','Masked prediction needs at least two nonconstant units.');
assert(size(train{1},1)==numel(model.unitMask) && size(test{1},1)==numel(model.unitMask), ...
    'embedding:Units','Prediction rows must agree with the fitted model.');
target=cellfun(@(x)x(model.unitMask,:),test,'UniformOutput',false);
baseTrain=cellfun(@(x)x(model.unitMask,:),train,'UniformOutput',false);
if strcmp(model.options.transform,'sqrt')
    target=cellfun(@sqrt,target,'UniformOutput',false);
    baseTrain=cellfun(@sqrt,baseTrain,'UniformOutput',false);
end
mu=mean(cat(2,baseTrain{:}),2);
sameLength=numel(unique(cellfun(@(x)size(x,2),[train;test])))==1;
if sameLength, psth=mean(cat(3,baseTrain{:}),3); else, psth=[]; end
units=find(model.unitMask); sse=0; constSSE=0; eventSSE=0; count=0;
for j=1:numel(units)
    observed=true(numel(model.unitMask),1); observed(units(j))=false;
    out=embedding.infer(model,test,observed);
    for t=1:numel(test)
        actual=target{t}(j,:);
        sse=sse+sum((actual-out.prediction{t}(j,:)).^2);
        constSSE=constSSE+sum((actual-mu(j)).^2);
        if sameLength, eventSSE=eventSSE+sum((actual-psth(j,:)).^2); end
        count=count+numel(actual);
    end
end
s=struct('sse',sse,'n',count,'mse',sse/count,'constantSSE',constSSE, ...
    'eventSSE',eventSSE,'r2Constant',NaN,'r2Event',NaN,'nUnits',numel(units));
if constSSE>0, s.r2Constant=1-sse/constSSE; end
if sameLength && eventSSE>0, s.r2Event=1-sse/eventSSE; else, s.eventSSE=NaN; end
end
