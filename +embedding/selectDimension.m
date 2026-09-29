function selection = selectDimension(D,method,dims,opts)
%SELECTDIMENSION Training-only trial CV for a final descriptive fit.
% Report nested crossValidate results, not these tuning scores, as performance.
if ~isfield(opts,'groupIds'), opts.groupIds=[]; end
fold=embedding.folds(numel(D),opts.innerFolds,opts.seed,opts.foldMode,opts.groupIds);
dims=unique(dims(:)'); loss=inf(numel(dims),opts.innerFolds); errors=cell(size(loss));
for k=1:numel(dims)
    for f=1:opts.innerFolds
        try
            p=opts.fitOptions; p.dimension=dims(k); p.seed=opts.seed+f;
            if ~strcmpi(method,'PCA'), p.smoothWidthMs=0; end
            m=embedding.fit(D(fold~=f),method,p);
            assert(m.fitDiagnostics.converged,'embedding:Unconverged','Fit did not converge.');
            s=embedding.predictionScore(m,D(fold~=f),D(fold==f)); loss(k,f)=s.mse;
        catch ex
            errors{k,f}=ex.message;
        end
    end
end
[v,k]=min(mean(loss,2));
selection=struct('dimension',NaN,'dims',dims,'mse',loss,'errors',{errors},'foldId',fold);
if isfinite(v), selection.dimension=dims(k); end
end
