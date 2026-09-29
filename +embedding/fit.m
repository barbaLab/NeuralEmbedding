function [model, result] = fit(D, method, p)
%FIT Fit PCA, FA or GPFA to binned count trials. See README for the contract.
% Training-only preprocessing and unit filtering; no trial standardization.
if nargin<3, p=struct(); end
p=embedding.options(p); D=embedding.trials(D);
method=upper(validatestring(method,{'PCA','FA','GPFA'}));
assert(strcmp(method,'PCA') || p.smoothWidthMs==0,'embedding:Presmoothing', ...
    'FA/GPFA require unsmoothed counts; smoothWidthMs must be zero.');
old=rng; cleanup=onCleanup(@()rng(old)); %#ok<NASGU>
rng(p.seed,'twister');
n=size(D{1},1); counts=cat(2,D{:});
rates=cell2mat(cellfun(@(x)sum(x,2)/(size(x,2)*p.binWidthMs/1000),D','UniformOutput',false));
activeFraction=mean(rates>=p.minRateHz,2);
observedRate=sum(counts,2)/(size(counts,2)*p.binWidthMs/1000);
if strcmp(p.transform,'sqrt'), a=sqrt(counts); else, a=counts; end
v=var(a,1,2);
mask=v>0 & observedRate>=p.minRateHz & activeFraction>=p.minActiveTrialFraction;
assert(sum(mask)>p.dimension || (strcmp(method,'PCA') && sum(mask)>=p.dimension), ...
    'embedding:Rank','Requested dimension exceeds available nonconstant units (FA/GPFA require d<N).');
if isempty(p.unitIds), p.unitIds=string(1:n); end
p.unitIds=string(p.unitIds(:));
assert(numel(p.unitIds)==n && numel(unique(p.unitIds))==n,'embedding:UnitIds','Unit IDs must be unique and match rows.');
model=struct('schemaVersion',2,'method',method,'options',p,'unitMask',mask, ...
    'inputUnitIds',p.unitIds,'unitIds',p.unitIds(mask),'mean',mean(a(mask,:),2), ...
    'scale',ones(sum(mask),1),'nTrainingTrials',numel(D),'nTrainingBins',size(counts,2), ...
    'observedRateHz',observedRate,'activeTrialFraction',activeFraction, ...
    'matlabVersion',version,'fitTimeUTC',char(datetime('now','TimeZone','UTC')));
if p.standardize, model.scale=sqrt(v(mask)); end
Y=embedding.transform(D,model); y=cat(2,Y{:});
assert(rank(y-mean(y,2))>=p.dimension,'embedding:Rank','Training data have insufficient numerical rank.');
model.observationMean=mean(y,2);
if strcmp(method,'PCA')
    [u,s,~]=svd(y-model.observationMean,'econ');
    ev=diag(s).^2/(size(y,2)-1);
    model.loadings=u(:,1:p.dimension);
    model.orthLoadings=model.loadings; model.orthTransform=eye(p.dimension);
    model.spectrum=ev; model.cumulativeVariance=cumsum(ev)/sum(ev);
    model.varianceDefinition='PCA covariance spectrum of training observations (after specified smoothing)';
    model.fitDiagnostics=struct('converged',true,'logLikelihood',[], 'restart',1);
else
    starts=cell(p.nStarts,1); paramsAll=cell(p.nStarts,1); best=-Inf; bestIdx=0;
    for r=1:p.nStarts
        rng(p.seed+r-1,'twister');
        try
            [fa,faLL]=embedding.GPFA.core_twostage.fastfa(y,p.dimension, ...
                'cyc',p.faMaxIterations,'tol',p.tolerance,'minVarFrac',p.minVarFraction,'verbose',p.verbose);
            assert(~isempty(fa) && all(isfinite(faLL)),'embedding:FAFit','FA initialization failed.');
            params=struct('C',fa.L,'d',fa.d,'R',diag(fa.Ph));
            if strcmp(method,'GPFA')
                params.covType='rbf'; params.gamma=(p.binWidthMs/p.startTauMs)^2*ones(1,p.dimension);
                params.eps=p.gpNoise*ones(1,p.dimension);
                params.notes=struct('learnKernelParams',true,'learnGPNoise',false,'RforceDiagonal',true);
                seq=embedding.sequence(Y);
                [params,~,LL,elapsed]=embedding.GPFA.core_gpfa.em(params,seq, ...
                    'emMaxIters',p.maxIterations,'tol',p.tolerance,'minVarFrac',p.minVarFraction, ...
                    'freqLL',1,'verbose',p.verbose);
                [~,score]=embedding.GPFA.core_gpfa.exactInferenceWithLL(seq,params,'getLL',true);
                limit=p.maxIterations;
            else
                LL=faLL; elapsed=[]; limit=p.faMaxIterations;
                S=params.C*params.C'+params.R; L=chol(S,'lower'); dy=y-params.d;
                score=-0.5*(numel(y)*log(2*pi)+size(y,2)*2*sum(log(diag(L)))+sum((L\dy).^2,'all'));
            end
            assert(isfinite(score) && all(isfinite(params.C),'all') && all(diag(params.R)>0), ...
                'embedding:NumericalFit','Nonfinite model or nonpositive observation variance.');
            delta=diff([LL(:);score]); monotone=all(delta>=-1e-6*max(1,max(abs(LL))));
            starts{r}=struct('restart',r,'logLikelihood',LL,'finalLogLikelihood',score, ...
                'iterationSeconds',elapsed,'converged',numel(LL)<limit && monotone, ...
                'monotoneLikelihood',monotone,'error','');
            paramsAll{r}=params;
            % Prefer converged starts; an unfinished higher likelihood does not
            % invalidate a converged solution. Unfinished-only fits are flagged.
            eligible=bestIdx==0 || (starts{r}.converged && ~starts{bestIdx}.converged) || ...
                (starts{r}.converged==starts{bestIdx}.converged && score>best);
            if monotone && eligible, best=score; bestIdx=r; end
        catch ex
            starts{r}=struct('restart',r,'converged',false,'error',getReport(ex,'extended','hyperlinks','off'));
        end
    end
    assert(bestIdx>0,'embedding:FitFailed','All starts failed: %s',strjoin(cellfun(@(s)s.error,starts,'UniformOutput',false),' | '));
    model.params=paramsAll{bestIdx}; model.loadings=model.params.C;
    [~,model.orthLoadings,model.orthTransform]=embedding.GPFA.util.orthogonalize(zeros(p.dimension,1),model.loadings);
    model.fitDiagnostics=starts{bestIdx}; model.restartDiagnostics=starts;
    shared=model.loadings*model.loadings';
    model.spectrum=sort(max(real(eig(shared)),0),'descend');
    model.cumulativeVariance=cumsum(model.spectrum)/trace(shared+model.params.R);
    model.sharedFraction=trace(shared)/trace(shared+model.params.R);
    model.varianceDefinition='Cumulative model-implied shared covariance / total model-implied covariance';
    model.fitDiagnostics.noiseFloorUnits=find(diag(model.params.R)<=p.minVarFraction*var(y,1,2)*1.001);
    if strcmp(method,'GPFA'), model.fitDiagnostics.timescaleMs=p.binWidthMs./sqrt(model.params.gamma); end
end
if nargout>1, result=embedding.infer(model,D); end
end
