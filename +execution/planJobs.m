function plan = planJobs(sessions, cfg, selectionAudit)
% PLANJOBS Freeze deterministic session-major analysis jobs.
%   plan = execution.planJobs(sessions,cfg,selectionAudit) is called AFTER
%   the coordinator finishes validated unit intersection and trial sampling.
%   The engine named by cfg.engine lists each session's jobs (see
%   execution.internal.engine): one per area for count callbacks, one per
%   population and fitting epoch for "epochs", one per session for
%   "taskStructure". This function performs no sampling.
%
%   PLAN is a struct array containing stable indices (AreaIndex is the job's
%   index within its session), JobID, cfg.seed+j, data/config/source/audit
%   hashes, the hash of the job's worker input, the engine's Selection,
%   memory estimate, artifact path and schema version. Absent areas remain
%   explicit jobs.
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
    engine = execution.internal.engine(cfg);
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
        dataHash = performance.hash(sessions(j));
        phase = "";
        if isfield(sessions(j), 'phase')
            phase = sessions(j).phase;
        end
        specs = engine.jobs(sessions(j), j, cfg);
        for ar = 1:numel(specs)
            area = specs(ar).Area;
            job = struct('Area', area, 'Selection', specs(ar).Selection);
            inputHash = performance.hash({dataHash, configHash, auditHash, j, ar, area});
            if ~isempty(fieldnames(job.Selection))  % count jobs keep their historical identity
                inputHash = performance.hash({inputHash, job.Selection});
            end
            id = sprintf('session%03d_%s%02d_%s', j, engine.label, ar, extractBefore(inputHash, 13));
            s = struct('JobID', id, 'SessionIndex', j, 'AreaIndex', ar, ...
                'Animal', sessions(j).animal, 'Session', sessions(j).session, ...
                'Phase', phase, 'Area', area, 'Selection', job.Selection, 'BaseSeed', cfg.seed+j, ...
                'DataHash', dataHash, 'ConfigHash', configHash, 'InputHash', inputHash, ...
                'TaskDataHash', performance.hash(engine.input(sessions(j), job)), ...
                'SourceHash', sourceHash, 'SourceRevision', sourceRevision, 'SelectionAuditHash', auditHash, ...
                'EstimatedBytes', engine.memory(sessions(j), cfg), ...
                'RelativeArtifactPath', fullfile('jobs', id, 'record.mat'), ...
                'PlanSchemaVersion', 2, 'MissingArea', specs(ar).MissingArea);
            plan = [plan;s];  %#ok<AGROW>
        end
    end
    assert(numel(unique(string({plan.JobID}))) == numel(plan), 'execution:DuplicateJob', 'Duplicate output IDs.');
end
