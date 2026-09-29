function run = buildNEobject_R03LesionStudy_revised(input, unitMap, outputDirectory, cfg)
%BUILDNEOBJECT_R03LESIONSTUDY_REVISED Refit and validate each session/area.
% input: nigeLab tank OR normalized sessions (see README).
% unitMap: validated channel/cluster/matched-unit mapping (tank input only).
% A NEW output directory is required; earlier runs are never overwritten.
if nargin<4, cfg=embedding.r03Config(); end
defaults=embedding.r03Config();
assert(isempty(setdiff(fieldnames(cfg),fieldnames(defaults))),'embedding:Config','Unknown R03 configuration fields.');
for f=string(fieldnames(defaults))', if ~isfield(cfg,f), cfg.(f)=defaults.(f); end, end
cfg.areas=string(cfg.areas(:)'); cfg.methods=upper(string(cfg.methods(:)'));
cfg.animals=string(cfg.animals(:)'); cfg.fitOptions=embedding.options(cfg.fitOptions);
assert(all(ismember(cfg.methods,["PCA","FA","GPFA"])) && ~isempty(cfg.methods), ...
    'embedding:Methods','Choose PCA, FA and/or GPFA.');
validateattributes(cfg.maxTrials,{'numeric'},{'scalar','positive'});
assert(isinf(cfg.maxTrials) || cfg.maxTrials==fix(cfg.maxTrials),'embedding:Trials','maxTrials must be integer or Inf.');
assert(~isfolder(outputDirectory) && ~isfile(outputDirectory),'embedding:Output','Choose a new output directory.');
if isa(input,'NeuralEmbedding') || (iscell(input) && all(cellfun(@(x)isa(x,'NeuralEmbedding'),input)))
    sessions=embedding.r03FromNE(input,cfg);
elseif isstruct(input) && isfield(input,'counts'), sessions=input;
else, sessions=embedding.r03FromTank(input,unitMap,cfg); end
assert(~isempty(sessions),'embedding:Sessions','No sessions supplied.');
required={'animal','session','phase','counts','time','binWidthMs','unitIds','area','trialIds','groupIds'};
assert(all(isfield(sessions,required)),'embedding:SessionSchema','Normalized session metadata are incomplete.');
sessions=sessions(:);
if ~isempty(cfg.animals), sessions=sessions(ismember(string({sessions.animal}),cfg.animals)); end
assert(~isempty(sessions),'embedding:Sessions','No selected animals.');
keys=strings(numel(sessions),1);
for j=1:numel(sessions)
    s=sessions(j); s.counts=embedding.trials(s.counts);
    assert(ismember(string(s.phase),["Pre","Post"]),'embedding:Phase','Use explicit Pre/Post phase labels.');
    assert(abs(s.binWidthMs-cfg.binWidthMs)<1e-8,'embedding:BinWidth','Session bin width disagrees with config.');
    assert(numel(s.unitIds)==size(s.counts{1},1) && numel(s.area)==numel(s.unitIds), ...
        'embedding:UnitMap','Unit IDs/areas must match count rows.');
    assert(numel(unique(string(s.unitIds)))==numel(s.unitIds),'embedding:UnitMap','Duplicate matched unit IDs.');
    assert(numel(s.trialIds)==numel(s.counts) && numel(unique(s.trialIds))==numel(s.counts) && numel(s.groupIds)==numel(s.counts), ...
        'embedding:TrialMap','Trial IDs must be unique; group IDs must preserve overlap/dependence.');
    if isfield(s,'conditions')
        assert(numel(s.conditions)==numel(s.counts),'embedding:Conditions','One condition label per trial required.');
    end
    assert(all(cellfun(@(x)size(x,2)==numel(s.time),s.counts)) && ...
        all(abs(diff(s.time)-cfg.binWidthMs/1000)<1e-8), 'embedding:Time','Provide matching bin-centre times.');
    sessions(j).counts=s.counts; sessions(j).unitIds=string(s.unitIds(:)); sessions(j).area=string(s.area(:));
    keys(j)=string(s.animal)+"/"+string(s.session);
end
assert(numel(unique(keys))==numel(keys),'embedding:Sessions','Duplicate animal/session keys.');
stream=RandStream('mt19937ar','Seed',cfg.seed);
audit=struct([]);
animals=unique(string({sessions.animal}),'stable');
for animal=animals
    ix=find(string({sessions.animal})==animal); ids=sessions(ix(1)).unitIds;
    if cfg.matchUnits
        for j=ix(2:end), ids=intersect(ids,sessions(j).unitIds,'stable'); end
        assert(~isempty(ids),'embedding:MatchedUnits','No common unit IDs for %s.',animal);
    end
    n=min(cellfun(@(x)numel(x),{sessions(ix).counts}));
    for j=ix
        s=sessions(j); originalTrials=s.trialIds; originalUnits=s.unitIds;
        if cfg.matchUnits
            [~,u]=ismember(ids,s.unitIds);
            s.counts=cellfun(@(x)x(u,:),s.counts,'UniformOutput',false); s.unitIds=ids; s.area=s.area(u);
            assert(isequal(s.area,sessions(ix(1)).area(ismember(sessions(ix(1)).unitIds,ids))), ...
                'embedding:UnitArea','Matched units have inconsistent area labels.');
        end
        nt=min(numel(s.counts),cfg.maxTrials); if cfg.matchTrialCounts, nt=min(nt,n); end
        selected=sort(randperm(stream,numel(s.counts),nt));
        s.counts=s.counts(selected); s.trialIds=s.trialIds(selected); s.groupIds=s.groupIds(selected);
        if isfield(s,'conditions'), s.conditions=s.conditions(selected); end
        if isfield(s,'alignmentTimes'), s.alignmentTimes=s.alignmentTimes(selected); end
        sessions(j)=s;
        a=struct('animal',s.animal,'session',s.session,'originalTrialIds',originalTrials, ...
            'selectedTrialIds',s.trialIds,'originalUnitIds',originalUnits,'selectedUnitIds',s.unitIds);
        audit=[audit;a]; %#ok<AGROW>
    end
end
mkdir(outputDirectory);
codeManifest=embedding.sourceManifest();
writetable(codeManifest,fullfile(outputDirectory,'code_manifest.csv'));
save(fullfile(outputDirectory,'inputs.mat'),'sessions','cfg','audit','-v7.3');
rows={}; results=cell(numel(sessions),numel(cfg.areas));
for j=1:numel(sessions)
    s=sessions(j);
    for ar=1:numel(cfg.areas)
        record=struct('animal',s.animal,'session',s.session,'phase',s.phase,'area',cfg.areas(ar), ...
            'models',struct(),'validation',[],'parallelAnalysis',[],'participationRatio',NaN,'error','');
        try
            u=s.area==cfg.areas(ar); if strcmpi(cfg.areas(ar),'All'), u=true(size(u)); end
            assert(any(u),'embedding:Area','No units for requested area.');
            D=cellfun(@(x)x(u,:),s.counts,'UniformOutput',false);
            p=cfg.fitOptions; p.binWidthMs=cfg.binWidthMs; p.unitIds=s.unitIds(u);
            opt=struct('outerFolds',cfg.outerFolds,'innerFolds',cfg.innerFolds,'seed',cfg.seed+j, ...
                'foldMode',cfg.foldMode,'groupIds',s.groupIds,'fitOptions',p,'useParallel',cfg.useParallel);
            record.validation=embedding.crossValidate(D,cfg.methods,cfg.dimensions,opt);
            raw=cellfun(@double,D,'UniformOutput',false);
            if strcmp(p.transform,'sqrt'), raw=cellfun(@sqrt,raw,'UniformOutput',false); end
            pr=diagnostics.pars.ParticipationRatio(); pr.standardize=p.standardize;
            record.participationRatio=diagnostics.ParticipationRatio(raw,pr);
            pa=diagnostics.pars.ParallelAnalysis(); pa.nShuffle=cfg.nShuffle;
            pa.seed=cfg.seed+j; pa.null=cfg.null; pa.standardize=p.standardize; pa.useParallel=cfg.useParallel;
            if isfield(s,'conditions'), pa.conditions=s.conditions; end
            if strcmpi(cfg.null,'trialShuffle')
                assert(isfield(s,'conditions'),'embedding:Conditions', ...
                    'trialShuffle requires explicit conditions; use one common label only for a homogeneous trial population.');
            end
            record.parallelAnalysis=diagnostics.ParallelAnalysis(raw,pa);
            for method=string(cfg.methods)
                selection=embedding.selectDimension(D,method,cfg.dimensions,opt);
                fitRecord=struct('selection',selection,'model',[],'inference',[],'error','');
                try
                    assert(isfinite(selection.dimension),'embedding:Selection','No validated dimension for final fit.');
                    fp=p; fp.dimension=selection.dimension; fp.seed=cfg.seed+j;
                    if method~="PCA", fp.smoothWidthMs=0; end
                    [fitRecord.model,fitRecord.inference]=embedding.fit(D,method,fp);
                    if ~fitRecord.model.fitDiagnostics.converged
                        fitRecord.error='Final refit did not converge; do not use it for downstream metrics.';
                    end
                catch ex
                    fitRecord.error=ex.message;
                end
                record.models.(method)=fitRecord;
            end
            t=record.validation.summary;
            t.animal=repmat(string(s.animal),height(t),1); t.session=repmat(string(s.session),height(t),1);
            t.phase=repmat(string(s.phase),height(t),1); t.area=repmat(cfg.areas(ar),height(t),1);
            rows{end+1}=t; %#ok<AGROW>
        catch ex
            record.error=ex.message;
        end
        results{j,ar}=record;
        save(fullfile(outputDirectory,sprintf('session%03d_area%02d.mat',j,ar)),'record','-v7.3');
    end
end
run=struct('config',cfg,'selectionAudit',audit,'codeManifest',codeManifest,'results',{results},'validation',table(), ...
    'scope','Embedding validation only; no animal-level biological inference');
run.inputCaveats=strings(0,1);
if isfield(sessions,'validationCaveat'), run.inputCaveats=unique(string({sessions.validationCaveat}))'; end
if ~isempty(run.inputCaveats), warning('embedding:InputCaveat','%s',strjoin(run.inputCaveats,' ')); end
if ~isempty(rows), run.validation=vertcat(rows{:}); writetable(run.validation,fullfile(outputDirectory,'validation.csv')); end
save(fullfile(outputDirectory,'run.mat'),'run','-v7.3');
end
