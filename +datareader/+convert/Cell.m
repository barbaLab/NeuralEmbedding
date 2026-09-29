function [D,TrialTime,nUnits,nTrial,Condition,Area,Dishomogeneous] = Cell(D,opts)
D=embedding.trials(D); nUnits=size(D{1},1); nTrial=numel(D);
lengths=cellfun(@(x)size(x,2),D); Dishomogeneous=numel(unique(lengths))>1;
if isempty(opts.time)
    TrialTime=cellfun(@(x)(0:size(x,2)-1)/opts.fs,D,'UniformOutput',false);
elseif iscell(opts.time)
    assert(numel(opts.time)==nTrial,'embedding:Time','One time vector per trial is required.');
    TrialTime=opts.time(:);
else
    assert(~Dishomogeneous,'embedding:Time','Variable length trials require time-vector cells.');
    TrialTime=repmat({opts.time(:)'},nTrial,1);
end
for j=1:nTrial
    assert(numel(TrialTime{j})==lengths(j) && all(abs(diff(TrialTime{j})-1/opts.fs)<1e-8), ...
        'embedding:Time','Time vectors must match sample counts and fs. Use bin centres, not linspace endpoints.');
end
Condition=string(opts.condition(:)); Area=string(opts.area(:));
end
