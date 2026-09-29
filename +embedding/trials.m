function D = trials(D)
%TRIALS Validate binned spike counts, neurons x time, one cell per trial.
if isnumeric(D)
    if ismatrix(D), D={D}; else, D=squeeze(num2cell(D,[1 2])); end
end
assert(iscell(D) && ~isempty(D),'embedding:Trials','Provide nonempty trial cells.');
D = D(:);
n = size(D{1},1);
assert(n>0,'embedding:Units','No neurons supplied.');
for k=1:numel(D)
    validateattributes(D{k},{'numeric'},{'2d','real','finite','nonnegative','nonempty'});
    assert(size(D{k},1)==n && size(D{k},2)>=2,'embedding:TrialSize', ...
        'All trials require the same neurons and at least two time bins.');
    assert(all(abs(nonzeros(D{k})-round(nonzeros(D{k})))<1e-9), ...
        'embedding:Counts','Input must contain binned spike counts, not rates or z-scores.');
    D{k}=full(double(D{k}));
end
end
