function plan = planJobs(sessions, cfg, selectionAudit)
% PLANJOBS Freeze deterministic session-major, area-minor analysis tasks.
%   plan = execution.planJobs(sessions,cfg,selectionAudit) is called AFTER
%   the coordinator finishes validated unit intersection and trial sampling.
%   Each session supplies counts, animal/session/phase, unit IDs, areas,
%   trial/group IDs, time and bin width. This function performs no sampling.
%
%   PLAN is a struct array containing stable indices, JobID, cfg.seed+j,
%   data/config/source/audit hashes, dispatched-area hash, memory estimate,
%   artifact path and schema version. Absent areas remain explicit jobs.
%   EstimatedBytes is a conservative scheduling bound, not measured peak RAM.
%
%   Execution-only options are excluded from the scientific config hash.
%   IDs, seeds and assembly order never depend on worker completion order.
%
%   See also execution.runJobs, execution.analyzeSessionArea, execution.verifyRun.
    if nargin < 3
        selectionAudit = struct([]);
    end
    assert(~isempty(sessions) && isfield(sessions, 'counts'), 'execution:Input', 'Normalized sessions required.');
    scientific = cfg;
    for f = ["execution", "useParallel"]
        if isfield(scientific, f)
            scientific = rmfield(scientific, f);
        end
    end
    configHash = performance.hash(scientific);
    source = execution.source(cfg);
    sourceHash = performance.hash(source);
    sourceRevision = performance.sourceRevision();
    auditHash = performance.hash(selectionAudit);
    plan = struct([]);
    for j = 1:numel(sessions)
        for ar = 1:numel(cfg.areas)
            area = string(cfg.areas(ar));
            u = string(sessions(j).area) == area;
            if any(strcmpi(area, ["All", "AllNeurons"]))
                u = true(size(u));
            end
            dataHash = performance.hash(sessions(j));
            inputHash = performance.hash({dataHash, configHash, auditHash, j, ar, area});
            id = sprintf('session%03d_area%02d_%s', j, ar, extractBefore(inputHash, 13));
            s = struct('JobID', id, 'SessionIndex', j, 'AreaIndex', ar, ...
                'Animal', sessions(j).animal, 'Session', sessions(j).session, ...
                'Phase', sessions(j).phase, 'Area', area, 'BaseSeed', cfg.seed+j, ...
                'DataHash', dataHash, 'ConfigHash', configHash, 'InputHash', inputHash, ...
                'TaskDataHash', performance.hash(execution.internal.areaSession(sessions(j), area)), ...
                'SourceHash', sourceHash, 'SourceRevision', sourceRevision, 'SelectionAuditHash', auditHash, ...
                'EstimatedBytes', performance.estimateMemory(sessions(j), cfg), ...
                'RelativeArtifactPath', fullfile('jobs', id, 'record.mat'), ...
                'PlanSchemaVersion', 2, 'MissingArea', ~any(u));
            plan = [plan;s];  %#ok<AGROW>
        end
    end
    assert(numel(unique(string({plan.JobID}))) == numel(plan), 'execution:DuplicateJob', 'Duplicate output IDs.');
end
