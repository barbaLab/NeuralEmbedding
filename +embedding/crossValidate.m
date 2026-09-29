function out = crossValidate(D, methods, dims, opts)
%CROSSVALIDATE Nested whole-trial CV with leave-neuron-out test prediction.
% Evaluates within-session neural prediction, not generalization to animals.
if nargin<4, opts=struct(); end
d=struct('outerFolds',5,'innerFolds',3,'seed',1,'foldMode','blocked', ...
    'groupIds',[],'fitOptions',struct(),'useParallel',false);
assert(isempty(setdiff(fieldnames(opts),fieldnames(d))),'embedding:CVOptions','Unknown CV options.');
for f=string(fieldnames(d))', if ~isfield(opts,f), opts.(f)=d.(f); end, end
D=embedding.trials(D); dims=unique(dims(:)'); methods=upper(string(methods(:)));
validateattributes(dims,{'numeric'},{'integer','positive','nonempty'});
base=embedding.options(opts.fitOptions);
outer=embedding.folds(numel(D),opts.outerFolds,opts.seed,opts.foldMode,opts.groupIds);
if isempty(opts.groupIds), opts.groupIds=(1:numel(D))'; end
n=numel(methods)*opts.outerFolds; results=cell(n,1);
if opts.useParallel
    assert(license('test','Distrib_Computing_Toolbox'),'embedding:Parallel','Parallel Computing Toolbox is unavailable.');
    parfor job=1:n, results{job}=runFold(job,D,methods,dims,opts,base,outer); end
else
    for job=1:n, results{job}=runFold(job,D,methods,dims,opts,base,outer); end
end
out=struct('outerFoldId',outer,'options',opts,'candidateDimensions',dims, ...
    'methods',methods,'folds',{results},'scope','Within-session whole-trial nested neural prediction');
rows=cell(n,1);
for j=1:n
    r=results{j}; rows{j}=table(string(r.method),r.fold,r.selectedDimension,r.score.mse, ...
        r.score.r2Constant,r.score.r2Event,r.score.nUnits,r.converged,string(r.error), ...
        'VariableNames',{'method','fold','dimension','mse','r2Constant','r2Event','nUnits','converged','error'});
end
out.summary=vertcat(rows{:});
end

function r=runFold(job,D,methods,dims,opts,base,outer)
m=ceil(job/opts.outerFolds); f=mod(job-1,opts.outerFolds)+1;
train=D(outer~=f); test=D(outer==f); groups=opts.groupIds(outer~=f);
r=struct('method',methods(m),'fold',f,'selectedDimension',NaN,'converged',false, ...
    'score',struct('mse',NaN,'r2Constant',NaN,'r2Event',NaN,'nUnits',NaN), ...
    'innerScores',[],'innerErrors',{{}},'model',[],'error','');
try
    inner=embedding.folds(numel(train),opts.innerFolds,opts.seed+f,opts.foldMode,groups);
    losses=inf(numel(dims),opts.innerFolds); errors=cell(size(losses));
    for k=1:numel(dims)
        for g=1:opts.innerFolds
            try
                p=base; p.dimension=dims(k); p.seed=opts.seed+10000*m+100*f+g;
                if methods(m)~="PCA", p.smoothWidthMs=0; end
                model=embedding.fit(train(inner~=g),methods(m),p);
                s=embedding.predictionScore(model,train(inner~=g),train(inner==g));
                if ~model.fitDiagnostics.converged
                    error('embedding:Unconverged','Candidate did not converge within the iteration budget.');
                end
                losses(k,g)=s.mse;
            catch ex
                errors{k,g}=ex.message;
            end
        end
    end
    r.innerScores=losses; r.innerErrors=errors; r.innerFoldId=inner;
    [score,k]=min(mean(losses,2));
    assert(isfinite(score),'embedding:CVFailed','No candidate converged in every inner fold. Inspect innerErrors.');
    r.selectedDimension=dims(k); p=base; p.dimension=dims(k); p.seed=opts.seed+10000*m+100*f;
    if methods(m)~="PCA", p.smoothWidthMs=0; end
    r.model=embedding.fit(train,methods(m),p);
    r.converged=r.model.fitDiagnostics.converged;
    r.score=embedding.predictionScore(r.model,train,test);
    if ~r.converged, r.error='Outer refit did not converge; score is diagnostic only.'; end
catch ex
    r.error=ex.message;
end
end
