function record = taskStructureJob(s, o)
% TASKSTRUCTUREJOB One job of the "taskStructure" engine: one session.
%   RECORD = taskStructureJob(S, O) audits and scores one normalized session
%   S (trialManifest and unitManifest already normalized) with the resolved
%   execution.options(..., "taskStructure") values O. No latent refits,
%   phase contrasts or inference occur.
%
%   Simultaneous views use common keys and one nested registry. Area-only
%   maximal coverage is audited separately. Equal-count controls also score
%   each selected native area on the SAME trials and fold registry.
%
%   RECORD has status "audit_complete", "complete", "provisional",
%   "partial", "blocked" or "failed", an error text, the alignment audit,
%   provenance gates, split registry, metric results, unit selections and
%   event-shift nulls. Failures are returned, not raised.
%
%   See also validateNE, execution.options, metrics.taskReliability.
    record = struct('sessionKey', string(s.animal)+"/"+string(s.session), ...
        'status', "blocked", 'error', "", 'metrics', {{}}, 'alignment', table(), ...
        'provenance', datareader.auditProvenance(s.trialManifest, s.unitManifest), ...
        'registry', [], 'unitSelections', table(), 'eventNulls', table());
    try
        payloads = datareader.sessionAreas(s);
        [views, record.alignment] = datareader.ensembleViews(payloads, s.trialManifest, ...
            struct('AllowProvisional', o.AllowProvisional));
        common = s.trialManifest(ismember(s.trialManifest.sample_id, ...
            record.alignment.sample_id(record.alignment.common)), :);
        split = o.CV;
        split.AllowProvisional = o.AllowProvisional;
        record.registry = embedding.splitRegistry(common, split);
        if strcmp(o.Profile, 'audit_only')
            record.status = "audit_complete";
        elseif record.registry.outerFolds < 2
            record.error = record.registry.reason;
        else
            task = o.Task;
            task.AllowProvisional = o.AllowProvisional;
            if ~isfield(task, 'Seed')
                task.Seed = o.CV.Seed;
            end
            for v = 1:numel(views)
                V = views{v};
                [V, selection] = metrics.ensembleControl(V, 'natural', o.CV.Seed);
                record.metrics{end+1} = scoreView(V, record.registry, task);
                record.unitSelections = [record.unitSelections;selection];
            end
            hasJoint = ~isempty(views) && string(views{end}.ensembleView) == "JOINT";
            if hasJoint
                for mode = string(o.JointControls)
                    repeats = 1;
                    if mode == "equalCount"
                        repeats = o.CountRepeats;
                    end
                    for rep = 1:repeats
                        [V, selection] = metrics.ensembleControl(views{end}, mode, o.CV.Seed+rep);
                        selection.repetition = repmat(rep, height(selection), 1);
                        % Store a separate selection table in each result;
                        % native identities survive both count controls.
                        candidates = {};
                        for a = unique(V.unitManifest.area)'
                            candidates{end+1} = datareader.areaView(V, a); %#ok<AGROW>
                        end
                        candidates{end+1} = V; %#ok<AGROW>
                        for c = 1:numel(candidates)
                            result = scoreView(candidates{c}, record.registry, task);
                            result.unitSelection = selection;
                            record.metrics{end+1} = result;
                        end
                    end
                end
            end
            nulls = {};
            for v = 1:numel(views)
                for rep = 1:o.EventShifts
                    V = metrics.eventShift(views{v}, o.CV.Seed+1000+rep);
                    q = scoreView(V, record.registry, task);
                    z = q.session;
                    z.null_id = repmat("event_shift_preserve_population", height(z), 1);
                    z.null_seed = repmat(o.CV.Seed+1000+rep, height(z), 1); nulls{end+1} = z;  %#ok<AGROW>
                end
            end
            if ~isempty(nulls)
                record.eventNulls = vertcat(nulls{:});
            end
            states = string(cellfun(@(x)x.status, record.metrics, 'UniformOutput', false));
            record.status = "complete";
            if any(states ~= "validated")
                record.status = "provisional";
            end
            if any(~cellfun(@(x)x.valid, record.metrics)) && record.status == "complete"
                record.status = "partial";
                record.error = "UNSUPPORTED_NATURAL_POPULATION_METRIC";
            end
            if ~hasJoint
                record.status = "partial";
                record.error = "JOINT_PROVENANCE_NOT_VALIDATED";
            end
        end
    catch ex
        record.status = "failed";
        record.error = string(ex.identifier)+": "+string(ex.message);
    end
end
function q = scoreView(V, R, o)
% scoreView metrics.taskReliability of one view, its tables labelled with view and control.
    q = metrics.taskReliability(V, R, o);
    control = "natural";
    seed = o.Seed;
    if isfield(V, 'controlId')
        control = V.controlId;
        seed = V.controlSeed;
    end
    for name = ["session", "byFold", "byTrial", "byTime", "byUnit", "byArea", "halves"]
        z = q.(name);
        n = height(z);
        z.ensemble_view = repmat(string(V.ensembleView), n, 1);
        z.control_id = repmat(control, n, 1);
        z.control_seed = repmat(seed, n, 1);
        z.input_hash = repmat(q.inputHash, n, 1);
        z.config_hash = repmat(q.configHash, n, 1);
        z.code_hash = repmat(q.codeHash, n, 1);
        q.(name) = z;
    end
end
