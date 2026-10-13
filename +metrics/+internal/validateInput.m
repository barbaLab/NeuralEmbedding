function in = validateInput(in)
assert(isstruct(in) && isscalar(in) && isfield(in,'schemaVersion') && in.schemaVersion==1, ...
    'metrics:Schema','Use metrics.input or a documented adapter (schema 1).');
required={'trials','unitIDs','model','preprocessing','coordinates','selection','fitTrialIDs','metadata'};
assert(all(isfield(in,required)),'metrics:Metadata','Incomplete metric input.');
assert(isfield(in.metadata,'Area') && isscalar(string(in.metadata.Area)) && ...
    strlength(string(in.metadata.Area))>0,'metrics:Metadata','Supply one explicit Area for this input.');
assert(all(isfield(in.coordinates,{'name','units','causal','supervision'})), ...
    'metrics:Coordinates','Coordinates require name, units, causal, and supervision.');
assert(~isempty(in.trials),'metrics:Input','No trials supplied.');
dim=size(in.trials(1).Z,2); keys=strings(numel(in.trials),1);
for r=1:numel(in.trials)
    t=in.trials(r);
    assert(all(isfield(t,{'Z','timeSeconds','valid','TrialID','OriginalTrialID','SessionID','AnimalID','ConditionID','Phase','GroupID','events','TaskEpoch'})), ...
        'metrics:Metadata','Incomplete trial metadata.');
    assert(isnumeric(t.Z) && ismatrix(t.Z) && isreal(t.Z) && size(t.Z,2)==dim,'metrics:Dimensions','Incompatible trial dimensions.');
    assert(iscolumn(t.timeSeconds) && numel(t.timeSeconds)==size(t.Z,1) && ...
        all(isfinite(t.timeSeconds)) && all(diff(t.timeSeconds)>0),'metrics:Time','Invalid physical timestamps.');
    assert(islogical(t.valid) && iscolumn(t.valid) && numel(t.valid)==size(t.Z,1),'metrics:Mask','Invalid row mask.');
    assert(all(isfinite(t.Z(t.valid,:)),'all'),'metrics:Nonfinite','Valid rows contain nonfinite values.');
    assert(isempty(t.TaskEpoch) || numel(t.TaskEpoch)==size(t.Z,1),'metrics:Labels','TaskEpoch must have one label per time row.');
    for f=["TrialID","OriginalTrialID","SessionID","AnimalID","ConditionID","GroupID","Phase"]
        assert(isstring(t.(f)) && isscalar(t.(f)) && ~ismissing(t.(f)) && strlength(t.(f))>0, ...
            'metrics:IDs','Malformed %s.',f);
    end
    keys(r)=t.AnimalID+"/"+t.SessionID+"/"+t.TrialID;
    if isfield(in,'rawCounts')
        x=in.rawCounts{r};
        assert(size(x,2)==size(t.Z,1) && size(x,1)==numel(in.unitIDs), ...
            'metrics:Counts','Counts must be neuron x time and align with unit IDs and trajectory rows.');
    end
end
assert(numel(unique(keys))==numel(keys),'metrics:IDs','TrialID must be unique within animal/session; use OriginalTrialID for copies.');
assert(numel(unique(string(in.unitIDs)))==numel(in.unitIDs),'metrics:IDs','Unit IDs must be unique within their matched population.');
end
