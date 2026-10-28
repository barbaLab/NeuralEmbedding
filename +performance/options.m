function p = options(p)
% OPTIONS Strict benchmark configuration. Timing never changes scientific options.
    if nargin < 1
        p = struct();
    end
    d = struct('Mode', 'serial', 'Workers', 1, 'Warmups', 1, 'Repetitions', 3, ...
        'Seed', 715, 'Profile', false, 'OutputDirectory', '', 'Reference', []);
    assert(isstruct(p) && isscalar(p), 'performance:Options', 'Expected a scalar struct.');
    assert(isempty(setdiff(fieldnames(p), fieldnames(d))), 'performance:Options', 'Unknown benchmark option.');
    for f = string(fieldnames(d))'
        if ~isfield(p, f)
            p.(f) = d.(f);
        end
    end
    p.Mode = validatestring(p.Mode, {'serial', 'cohort', 'inner'});
    for f = ["Workers", "Repetitions"]
        validateattributes(p.(f), {'numeric'}, {'scalar', 'integer', 'positive', 'finite'});
    end
    validateattributes(p.Warmups, {'numeric'}, {'scalar', 'integer', 'nonnegative', 'finite'});
    validateattributes(p.Seed, {'numeric'}, {'scalar', 'integer', 'nonnegative', 'finite'});
    validateattributes(p.Profile, {'logical'}, {'scalar'});
    assert(p.Workers == 1 || ~strcmp(p.Mode, 'serial'), 'performance:Options', 'Serial mode uses one worker.');
end
