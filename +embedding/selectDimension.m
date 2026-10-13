function selection=selectDimension(D,method,dims,opts)
%SELECTDIMENSION Training-only whole-trial CV for dimension selection.
% Uses embedding.cvOptions defaults; report crossValidate outer scores for
% performance. Supports the same count inputs as fit, including numeric 3-D.
if nargin<4, opts=struct(); end
opts=embedding.cvOptions(opts); D=datareader.trials(D);
method=upper(validatestring(method,{'PCA','FA','GPFA'}));
validateattributes(dims,{'numeric'},{'vector','real','finite','integer','positive','nonempty'});
dims=unique(dims(:)');
fold=embedding.folds(numel(D),opts.innerFolds,opts.seed,opts.foldMode,opts.groupIds);
n=numel(dims)*opts.innerFolds; losses=inf(n,1); errors=cell(n,1);
if opts.useParallel
    assert(license('test','Distrib_Computing_Toolbox'),'embedding:Parallel','Parallel Computing Toolbox is unavailable.');
    parfor job=1:n, [losses(job),errors{job}]=candidate(job,D,method,dims,fold,opts); end
else
    for job=1:n, [losses(job),errors{job}]=candidate(job,D,method,dims,fold,opts); end
end
losses=reshape(losses,numel(dims),opts.innerFolds); errors=reshape(errors,size(losses));
[best,k]=min(mean(losses,2));
selection=struct('dimension',NaN,'dims',dims,'mse',losses,'errors',{errors},'foldId',fold,'options',opts);
if isfinite(best), selection.dimension=dims(k); end
end
function [loss,message]=candidate(job,D,method,dims,fold,opts)
[k,f]=ind2sub([numel(dims),opts.innerFolds],job); loss=Inf; message='';
try
    p=opts.fitOptions; p.dimension=dims(k); p.seed=opts.seed+f;
    if method~="PCA", p.smoothWidthMs=0; end
    model=embedding.fit(D(fold~=f),method,p);
    assert(model.fitDiagnostics.converged,'embedding:Unconverged','Fit did not converge.');
    score=embedding.predictionScore(model,D(fold~=f),D(fold==f)); loss=score.mse;
catch ex
    message=ex.message;
end
end
