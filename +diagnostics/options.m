function p = options(name, p)
% OPTIONS Validated options for the two supported numerical diagnostics.
% Diagnostics consume neurons x time observations, explicitly transformed
% upstream if required. They do not fit preprocessing or perform inference.
    if nargin < 2
        p = struct();
    end
    name = validatestring(name, {'participationRatio', 'parallelAnalysis'});
    if strcmp(name, 'participationRatio')
        d = struct('input', 'observations', 'standardize', false);
    else
        d = struct('nShuffle', 500, 'pct', 95, 'seed', 1, 'standardize', false, ...
            'null', 'circularShift', 'conditions', [], 'useParallel', false);
    end
    assert(isstruct(p) && isscalar(p), 'diagnostics:Options', 'Options must be a scalar struct.');
    unknown = setdiff(fieldnames(p), fieldnames(d));
    assert(isempty(unknown), 'diagnostics:Options', 'Unknown diagnostic options: %s', strjoin(unknown, ', '));
    for f = string(fieldnames(d))'
        if ~isfield(p, f)
            p.(f) = d.(f);
        end
    end
    p.standardize = boolean(p.standardize);
    if strcmp(name, 'participationRatio')
        p.input = validatestring(p.input, {'observations', 'covariance'});
    else
        validateattributes(p.nShuffle, {'numeric'}, {'scalar', 'real', 'finite', 'integer', 'positive'});
        validateattributes(p.pct, {'numeric'}, {'scalar', 'real', 'finite', '>', 0, '<', 100});
        validateattributes(p.seed, {'numeric'}, {'scalar', 'real', 'finite', 'integer', 'nonnegative', ...
            '<=', 2^32-1});
        p.useParallel = boolean(p.useParallel);
        p.null = validatestring(p.null, {'circularShift', 'trialShuffle', 'independentBins'});
    end
end
function v = boolean(v)
    assert((isnumeric(v) || islogical(v)) && isscalar(v) && isreal(v) && ismember(v, [0 1]), ...
        'diagnostics:Options', 'Logical options must be scalar true/false.');
    v = logical(v);
end
