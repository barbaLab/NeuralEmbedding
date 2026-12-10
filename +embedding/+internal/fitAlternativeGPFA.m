function [model, result] = fitAlternativeGPFA(prepared, method, p)
% FITALTERNATIVEGPFA Adapt optional solvers to the existing fitted-model schema.
    lengths = embedding.internal.gpfaTrialContract(prepared.Y, method);
    if strcmp(method, 'GPFA_BLOCKINV')
        assert(p.startTauMs == 100 && p.gpNoise == .001, 'embedding:BackendOptions', ...
            'BlockInverse uses its pinned default kernel (100 ms, GP noise .001).');
    end
    if ~strcmp(method, 'GPFA_BLOCKINV')
        assert(~p.gpfaBackend.useCutTrials, 'embedding:BackendOptions', ...
            'useCutTrials applies only to BlockInverseGPFA.');
    end
    if ~strcmp(method, 'GPFA_FREQUENCY')
        assert(strcmp(p.gpfaBackend.taper, 'none'), 'embedding:BackendOptions', ...
            'Tapering applies only to frequency GPFA.');
    end
    if ~strcmp(method, 'GPFA_MGPLVM')
        assert(p.gpfaBackend.ard, 'embedding:BackendOptions', ...
            'The ard toggle applies only to bGPFA; frequency ARD is always enabled.');
    end
    if ~strcmp(method, 'GPFA_FREQUENCY')
        assert(p.gpfaBackend.minTimescaleMs == 0, 'embedding:BackendOptions', ...
            'minTimescaleMs applies only to frequency GPFA.');
    end
    assert(p.nStarts == 1, 'embedding:BackendOptions', ...
        'Optional GPFA backends currently support nStarts=1; run explicit independent fits.');
    if ~strcmp(method, 'GPFA_MGPLVM')
        assert(strcmp(p.gpfaBackend.precision, 'float64') && ...
            any(strcmp(p.gpfaBackend.device, {'auto', 'cpu'})), 'embedding:BackendOptions', ...
            'BlockInverse/frequency GPFA require CPU float64.');
        inferenceFields = ["inferMaxSteps", "inferLearningRate", "inferBurnin", ...
            "inferMcSamples", "inferTolerance", "scoreMcSamples", ...
            "fitCheckEvery", "fitMcSamples", "fitParameterTolerance"];
        defaults = embedding.options(struct(), "gpfaBackend");
        assert(isequal(rmfield(p.gpfaBackend, setdiff(fieldnames(p.gpfaBackend), inferenceFields)), ...
            rmfield(defaults, setdiff(fieldnames(defaults), inferenceFields))), ...
            'embedding:BackendOptions', 'Inference and stochastic-training monitor options apply only to bGPFA.');
    end
    oldRng = rng;
    cleanup = onCleanup(@()rng(oldRng));
    rng(p.seed, 'twister');
    switch method
        case 'GPFA_BLOCKINV'
            raw = embedding.internal.gpfaPython(prepared.Y, pythonOptions(p), 'blockinv', 'fit');
        case 'GPFA_MGPLVM'
            raw = embedding.internal.gpfaPython(prepared.Y, pythonOptions(p), 'mgplvm', 'fit');
        case 'GPFA_FREQUENCY'
            raw = embedding.internal.frequencyGPFA(prepared.Y, p);
    end
    model = prepared.model;
    assert(isequal(size(raw.C), [sum(model.unitMask), p.dimension]) && ...
        isequal(size(raw.R), [sum(model.unitMask), sum(model.unitMask)]) && ...
        all(isfinite(raw.C), 'all') && all(isfinite(raw.R), 'all') && ...
        all(diag(raw.R) > 0) && numel(raw.d) == sum(model.unitMask) && ...
        all(isfinite(raw.d), 'all'), 'embedding:NumericalFit', ...
        'Backend returned invalid observation parameters or nonpositive noise variance.');
    model.options = p;
    model.params = struct('C', raw.C, 'R', raw.R, 'd', raw.d(:));
    model.loadings = raw.C;
    model.orthLoadings = raw.orthLoadings;
    model.orthTransform = raw.orthTransform;
    model.fitDiagnostics = raw.diagnostics;
    model.fitDiagnostics.timescaleMs = raw.timescaleMs(:)';
    model.backendInfo = raw.diagnostics;
    model.backendInfo.sourceRevision = performance.sourceRevision();
    model.backendInfo.requestedLatentDim = p.dimension;
    model.backendInfo.binWidthMs = p.binWidthMs;
    model.backendInfo.inputUnitCount = numel(model.unitMask);
    model.backendInfo.retainedUnitCount = sum(model.unitMask);
    model.backendInfo.trialCount = numel(lengths);
    model.backendInfo.trialLengths = lengths;
    model.backendInfo.seed = p.seed;
    model.fitAcceptance = embedding.fitAcceptance(model);
    model.backendInfo.preprocessing = struct('transform', p.transform, 'standardize', p.standardize, ...
        'centering', 'training mean', 'smoothWidthMs', p.smoothWidthMs, ...
        'unitMask', model.unitMask, 'useCutTrials', p.gpfaBackend.useCutTrials);
    model.backendInfo.resolvedOptions = p;
    model.logLikelihood = raw.score;
    shared = raw.C*raw.C';
    model.spectrum = sort(max(real(eig(shared)), 0), 'descend');
    model.cumulativeVariance = cumsum(model.spectrum)/trace(shared+raw.R);
    model.sharedFraction = trace(shared)/trace(shared+raw.R);
    model.varianceDefinition = ...
        'Posterior-mean loading covariance / (loading covariance + mean noise); excludes loading uncertainty';
    if strcmp(method, 'GPFA_BLOCKINV')
        model.varianceDefinition = 'Cumulative model-implied shared covariance / total model-implied covariance';
        model.backendState = struct('timescaleMs', raw.timescaleMs);
    elseif strcmp(method, 'GPFA_FREQUENCY')
        model.backendState = raw.state;
    else
        % Variational latents are trial-specific fitted parameters. Exact input
        % identity permits reusing them after save/load, never hidden refitting.
        model.trainingInputHash = performance.hash(prepared.rawTrials);
        % Numeric generative state: frozen test-time inference needs no live Python object.
        model.backendState = raw.generative;
    end
    result = embedding.internal.gpfaResult(model, raw, lengths, true(numel(model.unitMask), 1));
    if strcmp(method, 'GPFA_MGPLVM')
        model.trainingResult = result;
    end
end

function q = pythonOptions(p)
% pythonOptions Python bridges receive the option set they were written for.
%   minTimescaleMs is a MATLAB-side frequency option and is always 0 here.
    q = p;
    q.gpfaBackend = rmfield(q.gpfaBackend, 'minTimescaleMs');
end
