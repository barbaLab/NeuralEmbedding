function r = result(in, entry, p)
    scientificModel = metrics.internal.scientificModel(in.model);
    scientificInput = in;
    scientificInput.model = scientificModel;
    t = in.trials;
    orig = string({t.AnimalID})+"/"+string({t.SessionID})+"/"+string({t.OriginalTrialID});
    count = struct('animals', numel(unique(string({t.AnimalID}))), 'sessions', numel(unique(string({t.AnimalID})+"/"+string({t.SessionID}))), ...
        'originalTrials', numel(unique(orig)), 'trialCopies', numel(t), 'units', numel(in.unitIDs), ...
        'dimensions', size(t(1).Z, 2), 'points', sum(arrayfun(@(x)sum(x.valid), t)));
    count.inputUnits = numel(in.unitIDs);
    if isstruct(in.model) && isfield(in.model, 'unitIds')
        count.units = numel(in.model.unitIds);
    elseif isstruct(in.model) && isfield(in.model, 'unitIDs')
        count.units = numel(in.model.unitIDs);
    end
    r = struct('name', entry.name, 'metricVersion', entry.metricVersion, 'schemaVersion', entry.outputSchemaVersion, ...
        'category', entry.category, 'methodStatus', entry.methodStatus, 'status', "insufficientData", ...
        'valid', false, 'value', NaN, 'primarySummary', "undefined", 'units', entry.units, 'estimates', struct(), ...
        'byTrial', table(), 'byTime', table(), 'byUnit', table(), 'byFold', table(), 'byResample', table(), ...
        'counts', count, 'parameters', p, 'coordinates', in.coordinates, 'normalization', struct(), ...
        'selection', in.selection, 'evaluationScope', string(p.EvaluationScope), ...
        'fitProvenance', struct('fitTrialIDs', in.fitTrialIDs, 'modelHash', performance.serializedHash(scientificModel), ...
        'matlabVersion', version, 'backendConverged', []), ...
        'randomness', struct('seed', p.Seed, 'globalRngChanged', false), ...
        'diagnostics', struct(), 'warnings', struct('code', {}, 'message', {}), 'references', entry.references, ...
        'metadata', in.metadata, 'ConfigHash', performance.serializedHash(p), 'FitHash', performance.serializedHash(scientificModel), ...
        'SourceDataHash', performance.serializedHash(scientificInput), 'CacheKey', "", 'implementation', entry);
    if isstruct(in.model) && isfield(in.model, 'fitDiagnostics') && isfield(in.model.fitDiagnostics, 'converged')
        r.fitProvenance.backendConverged = in.model.fitDiagnostics.converged;
    end
    for field = ["AnimalID", "SessionID", "Phase", "ConditionID"]
        r.metadata.(field) = unique(string({t.(char(field))}))';
    end
    r.metadata.OriginalTrialIDs = string({t.OriginalTrialID})';
    r.metadata.TrialIDs = string({t.TrialID})';
    r.metadata.Outcome = string({t.Outcome})';
    r.fitProvenance.sourceRevision = performance.sourceRevision();
    r.CacheKey = performance.serializedHash({r.SourceDataHash, r.FitHash, entry.metricVersion, p, in.coordinates, ...
        in.selection, in.fitTrialIDs, r.fitProvenance.sourceRevision});
    r.diagnostics.support = table();
    for j = 1:numel(t)
        mask = t(j).timeSeconds >= p.Window(1) & t(j).timeSeconds <= p.Window(2);
        row = metrics.internal.idTable(in, j);
        row.RequestedRows = sum(mask);
        row.ValidRows = sum(mask & t(j).valid);
        row.MissingRows = sum(mask & ~t(j).valid);
        row.FirstSampleSeconds = t(j).timeSeconds(1);
        row.LastSampleSeconds = t(j).timeSeconds(end);
        step = median(diff(t(j).timeSeconds));
        row.CoversRequestedWindow = (~isfinite(p.Window(1)) || p.Window(1) >= row.FirstSampleSeconds-step/2-1e-12) && ...
            (~isfinite(p.Window(2)) || p.Window(2) <= row.LastSampleSeconds+step/2+1e-12);
        r.diagnostics.support = [r.diagnostics.support;row];
    end
end
