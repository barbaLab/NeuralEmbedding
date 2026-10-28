function r = finish(r, value, summary, coverage)
% FINISH Apply the requested coverage requirement to a metric summary.
%   A finite value with inadequate coverage is retained as a partial-support
%   estimate rather than promoted to a valid primary result.
    if nargin < 4
        coverage = 1;
    end
    modelOnly = ismember(r.name, ["sharedVariance", "subspaceAlignment"]) || ...
        (r.name == "effectiveDimensionality" && strcmp(r.parameters.Target, 'sharedObservation'));
    if ~modelOnly && isfield(r.diagnostics, 'support') && ~isempty(r.diagnostics.support)
        support = r.diagnostics.support;
        if sum(support.RequestedRows) > 0
            coverage = min(coverage, sum(support.ValidRows)/sum(support.RequestedRows));
        end
        if any(~support.CoversRequestedWindow)
            coverage = min(coverage, mean(support.CoversRequestedWindow));
        end
    end
    r.primarySummary = string(summary);
    r.diagnostics.coverage = coverage;
    if isfinite(value) && coverage+1e-12 >= r.parameters.MinCoverage
        r.value = value;
        r.valid = true;
        r.status = "ok";
    elseif isfinite(value)
        r.status = "partial";
        r.estimates.partialSupportValue = value;
        r.warnings(end+1) = struct('code', "incompleteCoverage", 'message', ...
            "Requested temporal/point support is incomplete.");
    else
        r.status = "insufficientData";
    end
end
