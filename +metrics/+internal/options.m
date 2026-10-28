function p = options(entry, varargin)
    p = entry.defaultOptions;
    if numel(varargin) == 1 && isstruct(varargin{1})
        supplied = varargin{1};
    else
        assert(mod(numel(varargin), 2) == 0, 'metrics:Options', 'Use an options struct or name/value pairs.');
        supplied = struct();
        for j = 1:2:numel(varargin)
            supplied.(varargin{j}) = varargin{j+1};
        end
    end
    assert(isempty(setdiff(fieldnames(supplied), fieldnames(p))), 'metrics:Options', 'Unknown metric option.');
    for f = string(fieldnames(supplied))'
        p.(f) = supplied.(f);
    end
    validateattributes(p.Window, {'numeric'}, {'real', 'numel', 2, 'nonnan'});
    assert(p.Window(2) > p.Window(1), 'metrics:Window', 'Window must be increasing.');
    validateattributes(p.Seed, {'numeric'}, {'scalar', 'integer', 'nonnegative'});
    validateattributes(p.ChunkSize, {'numeric'}, {'scalar', 'integer', 'positive'});
    validateattributes(p.MinCoverage, {'numeric'}, {'scalar', '>=', 0, '<=', 1});
    assert(strcmp(p.Integration, 'rectangularBins'), 'metrics:Options', 'Supported integration: rectangularBins.');
    assert(strcmp(p.Derivative, 'central'), 'metrics:Options', ...
        'Supported derivative: central, unavailable endpoints.');
    validateattributes(p.AdditionalSmoothingSeconds, {'numeric'}, {'scalar', 'nonnegative', 'finite'});
    assert(p.AdditionalSmoothingSeconds == 0 || ismember(entry.name, ["tangling", "localFlowConsistency"]), ...
        'metrics:Options', 'Additional trajectory smoothing is supported only by the named derivative metrics.');
    p.Normalize = validatestring(p.Normalize, {'none', 'sessionRadius', 'referenceRadius'});
end
