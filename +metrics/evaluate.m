function r = evaluate(in, name, varargin)
% EVALUATE Canonical metric dispatcher. No biological inferential P values.
    entry = metrics.registry(name);
    p = metrics.internal.options(entry, varargin{:});
    in = metrics.internal.validateInput(in);
    original = in;
    % Malformed inputs/options throw; expected scientific insufficiency is typed.
    try
        [in, ~] = metrics.internal.select(in, p);
    catch ex
        if ~strcmp(ex.identifier, 'metrics:Insufficient')
            rethrow(ex);
        end
        r = metrics.internal.result(original, entry, p);
        r.warnings = struct('code', "emptySelection", 'message', string(ex.message));
        return;
    end
    r = metrics.internal.result(in, entry, p);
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
