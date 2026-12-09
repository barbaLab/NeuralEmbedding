function p = backends(p)
% BACKENDS Validate explicit numerical implementation choices.
%   p = performance.backends(userOptions) fills these reference defaults:
%     Prediction      - 'reference'; 'optimized' selects mean-only posterior
%                       conditioning for classical GPFA one-unit groups in
%                       embedding.predictUnits (same estimand).
%     PreparedFolds   - false; true reuses training-only fold preparation.
%     Density         - 'reference'; 'bulk' reuses full trial likelihoods.
%     GPFASolver      - 'reference'; 'cholesky' is an exact opt-in prototype.
%     ToeplitzBackend - 'reference'; 'qualifiedMex' explicitly requires the
%                       recorded compiled binary and never silently falls back.
%     MaxPreparedBytes- 1 GiB; bounds retained per-call fold caches.
%
%   These choices never change statistical definitions, data membership,
%   model dimensionality or seeds. A faster backend becomes a default only
%   after its saved numerical and representative performance gates pass.
%
%   Example:
%     opts.performance = struct('Prediction','optimized','PreparedFolds',true);
%     cv = embedding.crossValidate(counts,["PCA","FA","GPFA"],1:3,opts);
%
%   See also embedding.options, performance.compareResults.
    if nargin < 1
        p = struct();
    end
    d = struct('Prediction', 'reference', 'PreparedFolds', false, 'Density', 'reference', 'GPFASolver', 'reference', ...
        'ToeplitzBackend', 'reference', 'MaxPreparedBytes', 1024^3);
    assert(isstruct(p) && isscalar(p) && isempty(setdiff(fieldnames(p), fieldnames(d))), ...
        'performance:Backend', 'Unknown backend option.');
    for f = string(fieldnames(d))'
        if ~isfield(p, f)
            p.(f) = d.(f);
        end
    end
    p.Prediction = validatestring(p.Prediction, {'reference', 'optimized'});
    p.Density = validatestring(p.Density, {'reference', 'bulk'});
    p.GPFASolver = validatestring(p.GPFASolver, {'reference', 'cholesky'});
    p.ToeplitzBackend = validatestring(p.ToeplitzBackend, {'reference', 'qualifiedMex'});
    validateattributes(p.PreparedFolds, {'logical'}, {'scalar'});
    validateattributes(p.MaxPreparedBytes, {'numeric'}, {'scalar', 'positive', 'finite'});
end
