function out = epochDiagnostics(model, durationSec)
% EPOCHDIAGNOSTICS Expose numerical support separately from model convergence.
%   Timescales outside the sampled fitting domain are an identification
%   concern, not proof that a parameter is wrong or a low rank is biological.
    out = struct('fitDurationSec', durationSec, 'converged', model.fitDiagnostics.converged, ...
        'effectiveUnits', sum(model.unitMask), 'inputUnits', numel(model.unitMask), ...
        'timescaleSec', [], 'timescaleBeyondWindow', [], 'timescaleBelowBin', [], ...
        'restartTimescalesSec', {{}}, 'scientificStatus', "exploratory; not publication locked");
    if strcmp(model.method, 'GPFA')
        binSec = model.options.binWidthMs/1000;
        out.timescaleSec = embedding.internal.gpTimescales(model, binSec);
        out.timescaleBeyondWindow = out.timescaleSec >= min(durationSec);
        out.timescaleBelowBin = out.timescaleSec < binSec;
        out.restartSubspaceDistance = nan(1, numel(model.restartDiagnostics));
        basis = orth(model.loadings);
        if isfield(model, 'restartParameters')
            for j = 1:numel(model.restartParameters)
                p = model.restartParameters{j};
                if isstruct(p) && isfield(p, 'gamma')
                    other = orth(p.C);
                    out.restartSubspaceDistance(j) = norm(basis*basis'-other*other', 'fro');
                    out.restartTimescalesSec{j} = embedding.internal.gpTimescales(p, binSec);
                else
                    out.restartTimescalesSec{j} = [];
                end
            end
        end
        out.identificationStatus = "requires window/restart sensitivity; convergence alone is insufficient";
    end
end
