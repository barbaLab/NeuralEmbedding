function yes = Cell(D,opts)
yes=iscell(D) && ~isempty(D) && all(cellfun(@isnumeric,D));
if yes && nargin>1
    n=size(D{1},1);
    assert(numel(opts.area)==n,'embedding:Area','One area label per neuron required.');
    assert(numel(opts.condition)==numel(D),'embedding:Condition','One condition per trial required.');
end
end
