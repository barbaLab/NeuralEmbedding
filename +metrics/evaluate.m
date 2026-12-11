function r = evaluate(in, name, varargin)
% EVALUATE Canonical metric dispatcher. No biological inferential P values.
    entry = metrics.registry(name);
    p = options(entry, varargin{:});
    in = metrics.internal.validateInput(in);
    original = in;
    % Malformed inputs/options throw; expected scientific insufficiency is typed.
    try
        [in, ~] = select(in, p);
    catch ex
        if ~strcmp(ex.identifier, 'metrics:Insufficient')
            rethrow(ex);
        end
        r = result(original, entry, p);
        r.warnings = struct('code', "emptySelection", 'message', string(ex.message));
        return;
    end
    r = result(in, entry, p);
    acceptance = embedding.fitAcceptance(in.model);
    r.fitProvenance.acceptance = acceptance;
    if ~acceptance.accepted
        r.status = "fitRejected";
        r.warnings(end+1) = struct('code', "fitRejected", 'message', acceptance.reason);
        return;
    end
    % Stored fit-quality and CV-gate records are enforced where they exist;
    % models without them keep the earlier behaviour (see embedding.qualityGate).
    qualityGate = embedding.qualityGate(in.model);
    if ~qualityGate.usable
        r.status = qualityGate.status;
        r.warnings(end+1) = struct('code', qualityGate.status, 'message', string(qualityGate.reasons));
        return;
    end
    started = tic;
    if ~ismember(entry.name, ["cvPrediction", "flowPredictability", "taskPhaseDecoding", "taskReliability"])
        assert(strcmp(p.EvaluationScope, 'conditionalOnSuppliedEmbedding'), 'metrics:Options', ...
            'A supplied-model descriptive metric cannot be relabelled fullyCrossValidated.');
    end
    if entry.implementationStatus == "notImplemented"
        r.status = "notImplemented";
        r.warnings = struct('code', "optionalBackendDisabled", ...
            'message', "Optional reference/parity/assumption gates are not satisfied; no proxy is calculated.");
        return;
    end
    try
        geometry = ismember(entry.name, ["trajectoryDispersion", "tangling", "eventConvergence", ...
            "localFlowConsistency", "trajectoryLength"]);
        if geometry
            assert(numel(unique(string({in.trials.AnimalID}))) == 1 && numel(unique(string({in.trials.SessionID}))) == 1, ...
                'metrics:Population', 'Geometry requires one animal/session.');
            assert(p.PoolConditions || numel(unique(string({in.trials.ConditionID}))) == 1, ...
                'metrics:Population', 'Select one ConditionID or explicitly set PoolConditions=true.');
        end
        r = metrics.compute.(char(entry.name))(in, p, r);
    catch ex
        switch ex.identifier
            case {'metrics:Insufficient', 'metrics:Radius', 'metrics:Coverage'}
                r.status = "insufficientData";
            case 'metrics:Unsupported'
                r.status = "unsupported";
            case 'metrics:Numerical'
                r.status = "numericalFailure";
            otherwise
                rethrow(ex);
        end
        r.valid = false;
        r.value = NaN;
        r.warnings(end+1) = struct('code', string(ex.identifier), 'message', string(ex.message));
    end
    r.diagnostics.runtimeSeconds = toc(started);
    for field = ["byTrial", "byTime", "byUnit", "byFold", "byResample"]
        tab = r.(field);
        for id = ["AnimalID", "SessionID", "Phase", "Area", "ConditionID"]
            if ~ismember(id, string(tab.Properties.VariableNames)) && isfield(r.metadata, id)
                tab.(id) = repmat(join(unique(string(r.metadata.(id)(:))), "|"), height(tab), 1);
            end
        end
        r.(field) = tab;
    end
end

function p = options(entry, varargin)
    p = entry.defaultOptions;
    if numel(varargin) == 1 && isstruct(varargin{1})
        supplied = varargin{1};
    else
        assert(mod(numel(varargin), 2) == 0, 'metrics:Options', 'Use an options struct or name/value pairs.');
        supplied = struct();
        for j = 1:2:numel(varargin)
            supplied.(varargin{j}) = varargin{j+1};
        end
    end
    assert(isempty(setdiff(fieldnames(supplied), fieldnames(p))), 'metrics:Options', 'Unknown metric option.');
    for f = string(fieldnames(supplied))'
        p.(f) = supplied.(f);
    end
    validateattributes(p.Window, {'numeric'}, {'real', 'numel', 2, 'nonnan'});
    assert(p.Window(2) > p.Window(1), 'metrics:Window', 'Window must be increasing.');
    validateattributes(p.Seed, {'numeric'}, {'scalar', 'integer', 'nonnegative'});
    validateattributes(p.ChunkSize, {'numeric'}, {'scalar', 'integer', 'positive'});
    validateattributes(p.MinCoverage, {'numeric'}, {'scalar', '>=', 0, '<=', 1});
    assert(strcmp(p.Integration, 'rectangularBins'), 'metrics:Options', 'Supported integration: rectangularBins.');
    assert(strcmp(p.Derivative, 'central'), 'metrics:Options', ...
        'Supported derivative: central, unavailable endpoints.');
    validateattributes(p.AdditionalSmoothingSeconds, {'numeric'}, {'scalar', 'nonnegative', 'finite'});
    assert(p.AdditionalSmoothingSeconds == 0 || ismember(entry.name, ["tangling", "localFlowConsistency"]), ...
        'metrics:Options', 'Additional trajectory smoothing is supported only by the named derivative metrics.');
    p.Normalize = validatestring(p.Normalize, {'none', 'sessionRadius', 'referenceRadius'});
end

function [in, selection] = select(in, p)
    original = in.trials;
    keep = true(numel(original), 1);
    if strlength(string(p.ConditionID)) > 0
        keep = string({original.ConditionID})' == string(p.ConditionID);
    end
    assert(any(keep), 'metrics:Insufficient', 'No trials in requested condition.');
    in.trials = in.trials(keep);
    for f = ["rawCounts", "observations"]
        if isfield(in, f)
            in.(f) = in.(f)(keep);
        end
    end
    if ~isempty(p.Dimensions)
        validateattributes(p.Dimensions, {'numeric'}, {'integer', 'positive', 'vector'});
        assert(max(p.Dimensions) <= size(in.trials(1).Z, 2) && numel(unique(p.Dimensions)) == numel(p.Dimensions), ...
            'metrics:Dimensions', 'Invalid retained dimensions.');
        for j = 1:numel(in.trials)
            in.trials(j).Z = in.trials(j).Z(:, p.Dimensions);
        end
    end
    selection = struct('includedTrialIDs', string({in.trials.TrialID})', 'excludedTrialIDs', string({original(~keep).TrialID})', ...
        'OriginalTrialIDs', string({in.trials.OriginalTrialID})', 'Window', p.Window, 'Dimensions', p.Dimensions, ...
        'ConditionID', p.ConditionID, 'PoolConditions', p.PoolConditions, 'inputSelection', in.selection);
    in.selection = selection;
end

function r = result(in, entry, p)
    scientificModel = withoutVolatileFields(in.model);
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
        'fitProvenance', struct('fitTrialIDs', in.fitTrialIDs, ...
            'modelHash', performance.hash(scientificModel, FieldOrder="asGiven"), ...
        'matlabVersion', version, 'backendConverged', []), ...
        'randomness', struct('seed', p.Seed, 'globalRngChanged', false), ...
        'diagnostics', struct(), 'warnings', struct('code', {}, 'message', {}), 'references', entry.references, ...
        'metadata', in.metadata, 'ConfigHash', performance.hash(p, FieldOrder="asGiven"), ...
        'FitHash', performance.hash(scientificModel, FieldOrder="asGiven"), ...
        'SourceDataHash', performance.hash(scientificInput, FieldOrder="asGiven"), 'CacheKey', "", ...
        'implementation', entry);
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
    r.CacheKey = performance.hash({r.SourceDataHash, r.FitHash, entry.metricVersion, p, in.coordinates, ...
        in.selection, in.fitTrialIDs, r.fitProvenance.sourceRevision}, FieldOrder="asGiven");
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

function model = withoutVolatileFields(model)
% withoutVolatileFields Remove volatile timing fields from a model's cache identity.
%   Fitted parameters, convergence, masks, training options and software
%   versions remain part of the identity. The original model is retained by
%   its caller; this value is used only to hash scientifically identical fits.
    if isstruct(model)
        % Quality/CV-gate timestamps and refit timings are provenance, not
        % part of the fitted model; their verdicts stay in the identity.
        volatile = intersect(fieldnames(model), {'fitTimeUTC', 'iterationSeconds', ...
            'createdUTC', 'qualityRefit'});
        if ~isempty(volatile)
            model = rmfield(model, volatile);
        end
        for j = 1:numel(model)
            for f = string(fieldnames(model))'
                model(j).(f) = withoutVolatileFields(model(j).(f));
            end
        end
    elseif iscell(model)
        model = cellfun(@withoutVolatileFields, model, 'UniformOutput', false);
    end
end
