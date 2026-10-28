function r = taskReliability(in, p, r)
% TASKRELIABILITY Dispatcher bridge; all task computations use the public API.
    assert(isfield(in, 'rawCounts') && isfield(in.metadata, 'Ensemble'), ...
        'metrics:Unsupported', 'Use metrics.fromEnsemble with audited counts.');
    assert(isempty(p.Dimensions) && all(isinf(p.Window)) && strlength(string(p.ConditionID)) == 0 && strcmp(p.Normalize, 'none'), ...
        'metrics:TaskOptions', 'Task population/units/time must be selected explicitly before making its shared registry.');
    V = in.metadata.Ensemble;
    V.counts = in.rawCounts;
    V.trialKeys = string({in.trials.TrialID})';
    [ok, ix] = ismember(V.trialKeys, V.manifest.sample_id);
    assert(all(ok), 'metrics:TrialKeys', 'Unmapped trials.');
    V.manifest = V.manifest(ix, :);
    taskOptions = p.TaskOptions;
    if isfield(taskOptions, 'Seed')
        assert(taskOptions.Seed == p.Seed, 'metrics:TaskOptions', ...
            'TaskOptions.Seed must match the dispatcher Seed.');
    else
        taskOptions.Seed = p.Seed;
    end
    q = metrics.taskReliability(V, p.SplitRegistry, taskOptions);
    z = q.session(q.session.population_id == "NATURAL_ATTEMPTED" & q.session.metric_id == "event_template_gain", :);
    r.value = z.score;
    r.primarySummary = "pooled held-out event-template gain over training constant";
    r.status = q.status;
    r.valid = q.valid;
    r.estimates = q;
    r.byFold = q.byFold;
    r.byTrial = q.byTrial;
    r.byTime = q.byTime;
    r.byUnit = q.byUnit;
    r.diagnostics.provenanceStatus = q.status;
    r.diagnostics.registryHash = q.registryHash;
    r.normalization = struct('mode', string(q.options.Normalization), 'fittedOn', "outer_training_groups_only");
    if ~isfinite(r.value)
        r.status = "insufficientData";
        r.valid = false;
    end
end
