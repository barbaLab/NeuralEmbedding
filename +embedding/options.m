function p = options(p)
%OPTIONS Strict options shared by the count-based fitting API.
%
%   DESCRIPTION
%       Validate and merge user-supplied options with defaults. Throws an
%       error on unknown fields. All numeric fields are validated for type
%       and range.
%
%   DEFAULTS:
%       dimension              — 3
%       binWidthMs             — 20
%       transform              — 'sqrt'
%       standardize            — false
%       smoothWidthMs          — 0
%       minRateHz              — 0
%       minActiveTrialFraction — 0
%       unitIds                — [] (auto)
%       seed                   — 1
%       maxIterations          — 200
%       faMaxIterations        — 300
%       tolerance              — 1e-6
%       minVarFraction         — 0.01
%       startTauMs             — 100
%       gpNoise                — 1e-3
%       nStarts                — 1
%       verbose                — false
%
%   INPUTS:
%       p — (optional) user parameter struct
%
%   OUTPUTS:
%       p — validated parameter struct with all defaults filled in
%
%   USAGE:
%       p = options();
%       p = options(userPars);

    if nargin == 0
        p = struct();
    end

    assert(isstruct(p) && isscalar(p),'embedding:Options','Options must be a scalar struct.');

    % --- Defaults ---
    d = struct(...
        'dimension'              , 3, ...
        'binWidthMs'             , 20, ...
        'transform'              , 'sqrt', ...
        'standardize'            , false, ...
        'smoothWidthMs'          , 0, ...
        'minRateHz'              , 0, ...
        'minActiveTrialFraction' , 0, ...
        'unitIds'                , [], ...
        'seed'                   , 1, ...
        'maxIterations'          , 200, ...
        'faMaxIterations'        , 300, ...
        'tolerance'              , 1e-6, ...
        'minVarFraction'         , 0.01, ...
        'startTauMs'             , 100, ...
        'gpNoise'                , 1e-3, ...
        'nStarts'                , 1, ...
        'verbose'                , false);

    % --- Reject unknown fields ---
    unknown = setdiff(fieldnames(p), fieldnames(d));
    assert(isempty(unknown), ...
        'embedding:Options', 'Unknown options: %s', strjoin(unknown, ', '));

    % --- Fill missing fields with defaults ---
    for f = string(fieldnames(d))'
        if ~isfield(p, f)
            p.(f) = d.(f);
        end
    end

    % --- Validate numeric ranges ---
    validateattributes(p.dimension            , {'numeric'}, {'scalar', 'integer', 'positive'});
    validateattributes(p.binWidthMs           , {'numeric'}, {'scalar', 'finite', 'positive'});
    validateattributes(p.smoothWidthMs        , {'numeric'}, {'scalar', 'finite', 'nonnegative'});
    validateattributes(p.minRateHz            , {'numeric'}, {'scalar', 'finite', 'nonnegative'});
    validateattributes(p.minActiveTrialFraction, {'numeric'}, {'scalar', '>=', 0, '<=', 1});
    validateattributes(p.nStarts              , {'numeric'}, {'scalar', 'positive', 'integer'});
    validateattributes(p.seed                 , {'numeric'}, {'scalar', 'integer', 'nonnegative'});
    validateattributes(p.maxIterations        , {'numeric'}, {'scalar', 'integer', 'positive'});
    validateattributes(p.faMaxIterations      , {'numeric'}, {'scalar', 'integer', 'positive'});
    validateattributes(p.tolerance            , {'numeric'}, {'scalar', 'finite', 'positive'});
    validateattributes(p.minVarFraction       , {'numeric'}, {'scalar', '>', 0, '<', 1});
    validateattributes(p.startTauMs           , {'numeric'}, {'scalar', 'finite', 'positive'});
    validateattributes(p.gpNoise              , {'numeric'}, {'scalar', '>', 0, '<', 1});
    p.transform = validatestring(p.transform, {'sqrt', 'none'});
    for f=["standardize","verbose"]
        v=p.(f);
        assert((isnumeric(v)||islogical(v)) && isscalar(v) && isreal(v) && ismember(v,[0 1]), ...
            'embedding:Options','%s must be scalar true/false.',f);
        p.(f)=logical(v);
    end
    if ~isempty(p.unitIds)
        if isnumeric(p.unitIds), assert(all(isfinite(p.unitIds(:))),'embedding:UnitIds','Unit IDs must be finite.'); end
        p.unitIds=string(p.unitIds); p.unitIds=p.unitIds(:);
        assert(~any(ismissing(p.unitIds) | strlength(strtrim(p.unitIds))==0) && ...
            numel(unique(p.unitIds))==numel(p.unitIds),'embedding:UnitIds','Unit IDs must be unique and nonmissing.');
    end
end
