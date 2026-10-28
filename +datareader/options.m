function p = options(p)
% OPTIONS Explicit metadata for datareader.read; no preprocessing settings.
% fs is Hz; time is seconds. If both are absent, use 1000 Hz and time zero
% for the first sample. Missing area/condition labels become 'unspecified'.
    if nargin < 1
        p = struct();
    end
    d = struct('time', [], 'fs', [], 'area', [], 'condition', [], 'unitIds', [], ...
        'trialIds', [], 'groupIds', [], 'animal', "", 'session', "");
    assert(isstruct(p) && isscalar(p), 'datareader:Options', 'Options must be a scalar struct.');
    unknown = setdiff(fieldnames(p), fieldnames(d));
    assert(isempty(unknown), 'datareader:Options', 'Unknown reader options: %s', strjoin(unknown, ', '));
    for f = string(fieldnames(d))'
        if ~isfield(p, f)
            p.(f) = d.(f);
        end
    end
    if ~isempty(p.fs)
        validateattributes(p.fs, {'numeric'}, {'scalar', 'real', 'finite', 'positive'});
    end
end
