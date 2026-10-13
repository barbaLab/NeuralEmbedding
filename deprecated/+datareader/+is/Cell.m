function yes = Cell(D, opts)
%CELL Validate that data is a cell array of numeric matrices.
%
%   DESCRIPTION
%       Check whether input data conforms to the expected cell array format
%       for neural data processing. Validates structure and optionally
%       checks dimensionality of area and condition labels.
%
%   INPUTS:
%       D   — data to validate (cell array or other)
%       opts — (optional) parameter struct with fields:
%           area       — area labels (one per neuron)
%           condition  — condition labels (one per trial)
%
%   OUTPUTS:
%       yes — logical flag indicating valid cell array format
%
%   USAGE:
%       yes = Cell(D);
%       yes = Cell(D, opts);

    yes = iscell(D) && ~isempty(D) && all(cellfun(@isnumeric, D));

    if yes && nargin > 1
        n = size(D{1}, 1);
        assert(numel(opts.area) == n, 'embedding:Area', 'One area label per neuron required.');
        assert(numel(opts.condition) == numel(D), 'embedding:Condition', 'One condition per trial required.');
    end
end
