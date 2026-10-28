function p = options(p)
% OPTIONS One explicit parallel layer, bounded process workers and immutable jobs.
    if nargin < 1
        p = struct();
    end
    d = struct('ExecutionMode', 'serial', 'MaxWorkers', 2, 'MaxInFlight', 2, ...
        'MaxEstimatedRAMFraction', 0.6, 'AvailableRAMBytes', [], ...
        'Resume', false, 'ForceRecompute', false, 'OnError', 'record', 'Profile', false, 'PreserveLegacyRun', true);
    assert(isstruct(p) && isscalar(p) && isempty(setdiff(fieldnames(p), fieldnames(d))), ...
        'execution:Options', 'Unknown execution option or invalid struct.');
    for f = string(fieldnames(d))'
        if ~isfield(p, f)
            p.(f) = d.(f);
        end
    end
    p.ExecutionMode = validatestring(p.ExecutionMode, {'serial', 'cohort', 'inner'});
    p.OnError = validatestring(p.OnError, {'record', 'stop'});
    for f = ["MaxWorkers", "MaxInFlight"]
        validateattributes(p.(f), {'numeric'}, {'scalar', 'finite', 'integer', 'positive'});
    end
    assert(p.MaxInFlight <= p.MaxWorkers, 'execution:Options', 'MaxInFlight must not exceed MaxWorkers.');
    validateattributes(p.MaxEstimatedRAMFraction, {'numeric'}, {'scalar', 'positive', '<=', 1, 'finite'});
    if ~isempty(p.AvailableRAMBytes)
        validateattributes(p.AvailableRAMBytes, {'numeric'}, {'scalar', 'positive', 'finite'});
    end
    for f = ["Resume", "ForceRecompute", "Profile", "PreserveLegacyRun"]
        validateattributes(p.(f), {'logical'}, {'scalar'});
    end
    assert(~(p.Resume && p.ForceRecompute), 'execution:Options', ...
        'Resume and ForceRecompute are mutually exclusive.');
end
