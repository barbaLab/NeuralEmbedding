function gate = qualityGate(model)
% QUALITYGATE Whether a model's stored quality and CV records permit analysis.
%   GATE = embedding.qualityGate(MODEL) reads MODEL.fitQuality (from
%   embedding.fitQuality or embedding.fitWithQuality) and MODEL.cvGate (from
%   embedding.cvGate). It never recomputes them. metrics.evaluate calls it
%   after embedding.fitAcceptance.
%
%   GATE.usable is false, with GATE.status
%     "fitQualityFlagged"  the stored quality record did not pass and its
%                          policy has gateMetrics = true
%     "cvGateFailed"       the stored CV gate is not usable
%   Models without either record (supplied trajectories, legacy fits) are
%   usable with status "notAssessed": quality is enforced where it was
%   assessed, and its absence stays visible in GATE.reasons.
%
%   See also embedding.fitQuality, embedding.cvGate, metrics.evaluate.
    gate = struct('usable', true, 'status', "notAssessed", 'reasons', "no_quality_record");
    if isempty(model) || ~isstruct(model) || ~isscalar(model)
        return;
    end
    assessed = false;
    if isfield(model, 'fitQuality') && isstruct(model.fitQuality) && isfield(model.fitQuality, 'status')
        assessed = true;
        q = model.fitQuality;
        gated = isfield(q, 'policy') && isfield(q.policy, 'gateMetrics') && q.policy.gateMetrics;
        if gated && q.status == "flag"
            gate = struct('usable', false, 'status', "fitQualityFlagged", ...
                'reasons', strjoin(string(q.reasons), "; "));
            return;
        end
    end
    if isfield(model, 'cvGate') && isstruct(model.cvGate) && isfield(model.cvGate, 'usable')
        assessed = true;
        if ~model.cvGate.usable
            gate = struct('usable', false, 'status', "cvGateFailed", ...
                'reasons', strjoin(string(model.cvGate.reasons), "; "));
            return;
        end
    end
    if assessed
        gate = struct('usable', true, 'status', "pass", 'reasons', "");
    end
end
