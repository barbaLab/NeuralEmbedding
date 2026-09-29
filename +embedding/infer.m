function out = infer(model, D, observedUnits, unitIds)
%INFER Infer using fixed training parameters, optionally masking test units.
% observedUnits is an original-row logical mask. Masked values never enter inference.
% prediction is in transformed count units (sqrt counts if transform='sqrt'),
% with training centring/scaling undone, for the model's retained units.
assert(model.schemaVersion==2,'embedding:Schema','Refit with the current model format.');
D=embedding.trials(D); n=numel(model.unitMask);
assert(size(D{1},1)==n,'embedding:Units','Input row count differs from training.');
if nargin>=4
    assert(isequal(string(unitIds(:)),model.inputUnitIds),'embedding:UnitOrder','Matched unit IDs/order differ from training.');
end
if nargin<3 || isempty(observedUnits), observedUnits=true(n,1); end
assert(islogical(observedUnits) && numel(observedUnits)==n,'embedding:Mask','observedUnits must be an original-row logical mask.');
observedUnits=observedUnits(:); obs=observedUnits(model.unitMask);
assert(any(obs),'embedding:Mask','No retained observations remain.');
for k=1:numel(D), D{k}(~observedUnits,:)=0; end
Y=embedding.transform(D,model);
out=struct('latent',{{}},'nativeLatent',{{}},'prediction',{{}},'posteriorCovariance',{{}}, ...
    'observedLogLikelihood',NaN,'unitIds',model.unitIds,'observedUnits',observedUnits, ...
    'observationSpace',[model.options.transform ' counts']);
if strcmp(model.method,'GPFA')
    pars=model.params; pars.C=pars.C(obs,:); pars.d=pars.d(obs); pars.R=pars.R(obs,obs);
    YY=cellfun(@(x)x(obs,:),Y,'UniformOutput',false);
    [seq,ll]=embedding.GPFA.core_gpfa.exactInferenceWithLL(embedding.sequence(YY),pars,'getLL',true);
    out.observedLogLikelihood=ll;
end
for k=1:numel(D)
    switch model.method
        case 'PCA'
            C=model.loadings(obs,:);
            z=pinv(C)*(Y{k}(obs,:)-model.observationMean(obs));
            pred=model.loadings*z+model.observationMean;
            V=[];
        case 'FA'
            C=model.params.C(obs,:); R=model.params.R(obs,obs);
            V=(eye(size(C,2))+C'*(R\C))\eye(size(C,2));
            z=V*C'*(R\(Y{k}(obs,:)-model.params.d(obs)));
            pred=model.params.C*z+model.params.d;
            V=repmat(V,1,1,size(z,2));
        case 'GPFA'
            z=seq(k).xsm; V=seq(k).Vsm;
            pred=model.params.C*z+model.params.d;
    end
    out.nativeLatent{k,1}=z;
    out.latent{k,1}=model.orthTransform*z;
    out.prediction{k,1}=pred.*model.scale+model.mean;
    if isempty(V)
        out.posteriorCovariance{k,1}=[];
    else
        VV=zeros(size(V));
        for t=1:size(V,3), VV(:,:,t)=model.orthTransform*V(:,:,t)*model.orthTransform'; end
        out.posteriorCovariance{k,1}=VV;
    end
end
end
