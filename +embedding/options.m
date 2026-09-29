function p = options(p)
%OPTIONS Strict options shared by the count-based fitting API.
if nargin == 0, p = struct(); end
d = struct('dimension',3,'binWidthMs',20,'transform','sqrt', ...
    'standardize',false,'smoothWidthMs',0,'minRateHz',0, ...
    'minActiveTrialFraction',0,'unitIds',[],'seed',1,'maxIterations',200, ...
    'faMaxIterations',300,'tolerance',1e-6,'minVarFraction',0.01, ...
    'startTauMs',100,'gpNoise',1e-3,'nStarts',1,'verbose',false);
unknown = setdiff(fieldnames(p),fieldnames(d));
assert(isempty(unknown),'embedding:Options','Unknown options: %s',strjoin(unknown,', '));
for f = string(fieldnames(d))', if ~isfield(p,f), p.(f)=d.(f); end, end
validateattributes(p.dimension,{'numeric'},{'scalar','integer','positive'});
validateattributes(p.binWidthMs,{'numeric'},{'scalar','finite','positive'});
validateattributes(p.smoothWidthMs,{'numeric'},{'scalar','finite','nonnegative'});
validateattributes(p.minRateHz,{'numeric'},{'scalar','finite','nonnegative'});
validateattributes(p.minActiveTrialFraction,{'numeric'},{'scalar','>=',0,'<=',1});
validateattributes(p.nStarts,{'numeric'},{'scalar','positive','integer'});
validateattributes(p.seed,{'numeric'},{'scalar','integer','nonnegative'});
validateattributes(p.maxIterations,{'numeric'},{'scalar','integer','positive'});
validateattributes(p.faMaxIterations,{'numeric'},{'scalar','integer','positive'});
validateattributes(p.tolerance,{'numeric'},{'scalar','finite','positive'});
validateattributes(p.minVarFraction,{'numeric'},{'scalar','>',0,'<',1});
validateattributes(p.startTauMs,{'numeric'},{'scalar','finite','positive'});
validateattributes(p.gpNoise,{'numeric'},{'scalar','>',0,'<',1});
p.transform = validatestring(p.transform,{'sqrt','none'});
end
