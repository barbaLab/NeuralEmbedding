function sessions = r03FromNE(objects,cfg)
%R03FROMNE Reuse original counts; stable row identity is validated for R03.
% No old fit, preprocessing cache, time mask or dimension is reused.
% Absolute trial timing is absent in historical objects; CV is provisional
% until supplied group IDs have accounted for overlapping trial windows.
if iscell(objects), objects=[objects{:}]; end
assert(isa(objects,'NeuralEmbedding'),'embedding:NEInput','Supply NeuralEmbedding objects.');
sessions=struct([]);
for k=1:numel(objects)
    ne=objects(k); animal=string(ne.Animal); label=string(ne.Session);
    if ~isempty(cfg.animals) && ~ismember(animal,cfg.animals), continue; end
    if startsWith(lower(label),'prelesion'), phase="Pre";
    elseif startsWith(lower(label),'postlesion'), phase="Post";
    else, error('embedding:Phase','Unrecognized R03 session %s.',label); end
    D=embedding.trials(ne.D); times=ne.RawTime; n=size(D{1},1);
    assert(numel(times)==numel(D),'embedding:Time','Stored trial times are incomplete.');
    area=string(ne.Area(:));
    assert(numel(area)==n,'embedding:Area','Stored area labels disagree with count rows.');
    ids=string(ne.UnitIds(:));
    if isempty(ids)
        ids="row"+string((1:n)');
        identity='Stable per-animal row order; longitudinal matching confirmed by data owner';
    else, identity='Stored unit IDs'; end
    B=cell(size(D)); centre=[];
    for j=1:numel(D)
        tt=double(times{j}(:)'); dt=median(diff(tt));
        assert(numel(tt)==size(D{j},2) && dt>0 && all(abs(diff(tt)-dt)<1e-10), ...
            'embedding:Time','Stored time axis must be regular and agree with raw bins.');
        step=cfg.binWidthMs/1000/dt;
        assert(abs(step-round(step))<1e-6,'embedding:BinWidth', ...
            'Requested bin width is not an integer multiple of the stored raw sampling interval.');
        step=round(step);
        ix=find(tt>=cfg.window(1)-dt*1e-6 & tt<cfg.window(2)-dt*1e-6);
        assert(numel(ix)>=2*step && mod(numel(ix),step)==0, ...
            'embedding:Window','Stored counts must span the requested window with whole bins.');
        nb=numel(ix)/step;
        B{j}=reshape(sum(reshape(D{j}(:,ix),n,step,nb),2),n,nb);
        t=mean(reshape(tt(ix),step,nb),1);
        if isempty(centre), centre=t; else, assert(isequal(t,centre),'embedding:Time','Trial time grids differ.'); end
    end
    nt=numel(D); conditions=string(ne.Conditions(:));
    if isempty(conditions), conditions=repmat("unspecified",nt,1); end
    assert(numel(conditions)==nt,'embedding:Conditions','Stored trial labels disagree with counts.');
    note="Absolute trial timing unavailable; window independence and chronological trial order are unverified.";
    s=struct('animal',animal,'session',label,'phase',phase,'counts',{B}, ...
        'time',centre,'binWidthMs',cfg.binWidthMs,'unitIds',ids,'area',area, ...
        'trialIds',(1:nt)','groupIds',(1:nt)','conditions',conditions, ...
        'provenance',struct('source','NeuralEmbedding.D','unitIdentity',identity, ...
        'originalRawBinWidthMs',dt*1000,'rawTimeStart',times{1}(1),'rawTimeEnd',times{1}(end), ...
        'trialIdentity','Saved trial row order; original acquisition trial IDs unavailable'), ...
        'validationCaveat',note);
    sessions=[sessions;s]; %#ok<AGROW>
end
assert(~isempty(sessions),'embedding:Sessions','No selected NE sessions.');
% Stable rows must have the same identities and area assignments in every session.
for a=unique(string({sessions.animal}))
    ix=find(string({sessions.animal})==a);
    for j=ix(2:end)
        assert(isequal(sessions(ix(1)).unitIds,sessions(j).unitIds) && ...
            isequal(sessions(ix(1)).area,sessions(j).area), ...
            'embedding:RowMatching','Stored rows/areas differ across sessions for %s.',a);
    end
end
end
