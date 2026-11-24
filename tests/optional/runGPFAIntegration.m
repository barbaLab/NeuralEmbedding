function results = runGPFAIntegration(outputDir)
% RUNGPFAINTEGRATION Explicit optional MATLAB/Python validation.
%   Configure pyenv yourself before calling. Core CI does not need Python.
    assert(~isfolder(outputDir), 'validation:Output', 'Use a new validation output directory.');
    mkdir(outputDir);
    root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    oldPath = path;
    cleanup = onCleanup(@()path(oldPath));
    addpath(fullfile(root, 'tests', 'fixtures'));
    info = embedding.checkGPFAEnvironment();
    [D, truth, p] = gpfaBackendFixture();
    p.maxIterations = 500;
    source = gpfaValidationSource(outputDir, p);
    source.inputHash = performance.hash(struct('counts', {D}, 'knownLatents', {truth}));
    save(fullfile(outputDir, 'fixture.mat'), 'D', 'truth', 'p', '-v7');
    records = struct([]);
    models = cell(1, 4);
    inferred = cell(1, 4);
    methods = ["GPFA", "GPFA_BLOCKINV", "GPFA_MGPLVM", "GPFA_FREQUENCY"];
    for ii = 1:numel(methods)
        p.gpfaBackend.device = 'cpu';
        timer = tic;
        before = rng;
        [models{ii}, inferred{ii}] = embedding.fit(D, methods(ii), p);
        elapsed = toc(timer);
        assert(isequal(rng, before), 'validation:RNG', 'MATLAB RNG changed.');
        z = cat(2, inferred{ii}.latent{:});
        assert(isequal(size(z), [3 500]) && isreal(z) && all(isfinite(z), 'all'));
        recovery = similarity(z, cat(2, truth{:}));
        assert(recovery > .8, 'validation:Recovery', 'Known-latent recovery failed for %s.', methods(ii));
        file = fullfile(outputDir, methods(ii)+"-fit.mat");
        model = models{ii};
        save(file, 'model', '-v7');
        loaded = load(file);
        replay = embedding.infer(loaded.model, D);
        assert(max(abs(cat(2, replay.latent{:})-z), [], 'all') < 1e-8);
        meta = struct('AnimalID', "synthetic", 'SessionID', "fixture", 'Phase', "NA", ...
            'Area', "population", 'ConditionID', "task", 'TrialID', "t"+(1:5)');
        metricInput = metrics.fromEmbedding(loaded.model, inferred{ii}, D, (0:99)'*.02, meta);
        metric = metrics.evaluate(metricInput, 'trajectoryLength');
        acceptance = embedding.fitAcceptance(model);
        assert(metric.valid == acceptance.accepted, 'validation:Metric', 'Fit acceptance was not enforced.');
        if ~acceptance.accepted
            assert(metric.status == "fitRejected" && isnan(metric.value), 'validation:Metric', ...
                'Rejected diagnostic fits must not produce a usable metric.');
        end
        records(ii).method = methods(ii);
        records(ii).wallSeconds = elapsed;
        records(ii).minimumCanonicalCorrelation = recovery;
        records(ii).converged = model.fitDiagnostics.converged;
        records(ii).fitAccepted = acceptance.accepted;
        records(ii).acceptanceReason = acceptance.reason;
        records(ii).metricValid = metric.valid;
        records(ii).maximumIterations = p.maxIterations;
        if isfield(model.fitDiagnostics, 'iterations')
            records(ii).iterationsCompleted = model.fitDiagnostics.iterations;
        else
            records(ii).iterationsCompleted = numel(model.fitDiagnostics.logLikelihood);
        end
        records(ii).device = "cpu";
        records(ii).precision = "float64";
        records(ii).mexUsed = false;
        if isfield(model, 'backendInfo')
            records(ii).status = string(model.backendInfo.status);
            records(ii).mexUsed = isfield(model.backendInfo, 'mexUsed') && model.backendInfo.mexUsed;
        else
            records(ii).status = "classical EM convergence diagnostic";
        end
    end
    pairwise = eye(4);
    for ii = 1:4
        for jj = 1:ii-1
            pairwise(ii, jj) = similarity(cat(2, inferred{ii}.latent{:}), cat(2, inferred{jj}.latent{:}));
            pairwise(jj, ii) = pairwise(ii, jj);
        end
    end
    assert(all(pairwise > .8, 'all'), 'validation:Alignment', 'Cross-backend trajectory mismatch.');
    unequal = D;
    unequal{2} = unequal{2}(:, 1:71);
    [blockModel, variable] = embedding.fit(unequal, 'GPFA_BLOCKINV', p);
    assert(isequal(cellfun(@(x)size(x, 2), variable.latent), [100;71;100;100;100]));
    observed = true(18, 1); observed(2) = false;
    masked = embedding.infer(blockModel, unequal, observed);
    altered = unequal; altered{1}(2, :) = 999;
    maskedAgain = embedding.infer(blockModel, altered, observed);
    assert(isequal(masked.latent, maskedAgain.latent), 'validation:Leakage', 'Masked target entered inference.');
    heldout = heldoutChecks(methods, D, truth, p, 'cpu');
    cuda = struct('tested', false, 'reason', 'CUDA unavailable');
    if info.cudaAvailable
        p.gpfaBackend.device = 'cuda';
        timer = tic;
        [gpuModel, gpu] = embedding.fit(D, 'GPFA_MGPLVM', p);
        cuda = struct('tested', true, 'wallSeconds', toc(timer), ...
            'similarityCPU', similarity(cat(2, inferred{3}.latent{:}), cat(2, gpu.latent{:})), ...
            'similarityTruth', similarity(cat(2, truth{:}), cat(2, gpu.latent{:})), ...
            'metadata', gpuModel.backendInfo);
        assert(cuda.similarityCPU > .8 && cuda.similarityTruth > .8, 'validation:CUDA', 'CUDA recovery failed.');
        cuda.heldout = heldoutChecks("GPFA_MGPLVM", D, truth, p, 'cuda');
        cuda.heldoutSimilarityCPU = similarity(cuda.heldout.testLatent, heldout(3).testLatent);
        assert(cuda.heldoutSimilarityCPU > .8, 'validation:CUDA', 'CUDA held-out inference disagrees with CPU.');
        cuda.heldout = rmfield(cuda.heldout, 'testLatent');
    end
    heldout = rmfield(heldout, 'testLatent');
    results = struct('environment', info, 'records', records, 'pairwiseSimilarity', pairwise, ...
        'cuda', cuda, 'heldout', heldout, 'units', 18, 'trials', 5, 'binsPerTrial', 100, ...
        'dimension', 3, 'source', source);
    writetable(struct2table(records), fullfile(outputDir, 'integration.csv'));
    writetable(struct2table(heldout), fullfile(outputDir, 'heldout.csv'));
    save(fullfile(outputDir, 'integration.mat'), 'results', '-v7');
    writeJSON(fullfile(outputDir, 'integration.json'), results);
    disp(struct2table(records));
    finalizeGPFAEvidence(outputDir, source);
end

function s = similarity(a, b)
    a = a-mean(a, 2);
    b = b-mean(b, 2);
    s = min(svd(orth(a')'*orth(b')));
end

function records = heldoutChecks(methods, D, truth, p, device)
% heldoutChecks Fit on trials 1-3, then check trials 4-5 never seen by fit.
%   Records separate fit/infer/score/predict timings, frozen-model, leakage and
%   positive-control checks, and the backend's own score semantics.
    p.gpfaBackend.device = device;
    trainIdx = 1:3;
    testIdx = 4:5;
    target = [2 7 11 16];
    records = struct([]);
    for ii = 1:numel(methods)
        method = string(methods(ii));
        arguments = struct();
        if startsWith(method, 'GPFA_')
            arguments = struct('ForceInference', true);
        end
        timer = tic;
        model = embedding.fit(D(trainIdx), method, p);
        fitSeconds = toc(timer);
        before = performance.hash(model);
        timer = tic;
        out = embedding.infer(model, D(testIdx), [], [], arguments);
        inferSeconds = toc(timer);
        latent = cat(2, out.latent{:});
        assert(isequal(size(latent), [3 200]) && isreal(latent) && all(isfinite(latent), 'all'), ...
            'validation:Heldout', 'Invalid held-out latent for %s.', method);
        similarityTruth = similarity(latent, cat(2, truth{testIdx}));
        assert(similarityTruth > .8, 'validation:Heldout', 'Held-out recovery failed for %s.', method);
        timer = tic;
        score = embedding.scoreTrials(model, D(testIdx));
        scoreSeconds = toc(timer);
        timer = tic;
        prediction = embedding.predictUnits(model, D(testIdx), target);
        predictSeconds = toc(timer);
        assert(prediction.score.r2Constant > 0, 'validation:Predictive', ...
            'Leave-unit-out prediction is no better than the training mean for %s.', method);
        % Leakage: arbitrary target activity must not move latents or predictions.
        altered = D(testIdx);
        for kk = 1:numel(altered)
            altered{kk}(target, :) = altered{kk}(target, :)+250;
        end
        again = embedding.predictUnits(model, altered, target, struct('LogDensity', false));
        leakage = max(abs(cat(2, again.latent{:})-cat(2, prediction.latent{:})), [], 'all');
        assert(leakage < 1e-8, 'validation:Leakage', 'Target units entered inference for %s.', method);
        moved = D(testIdx);
        moved{1}(1, :) = moved{1}(1, :)+250;
        change = max(abs(cat(2, embedding.predictUnits(model, moved, target, ...
            struct('LogDensity', false)).latent{:})-cat(2, prediction.latent{:})), [], 'all');
        assert(change > 1e-3, 'validation:Leakage', 'Observed-unit control did not move %s.', method);
        assert(strcmp(performance.hash(model), before), 'validation:Frozen', ...
            'Inference changed the fitted %s model.', method);
        frozen = true;
        peakBytes = 0;
        if isfield(out, 'inference') && isfield(out.inference, 'frozenParametersUnchanged')
            frozen = logical(out.inference.frozenParametersUnchanged);
            peakBytes = out.inference.peakAllocatedBytes;
        end
        assert(frozen, 'validation:Frozen', 'Upstream freeze check failed for %s.', method);
        records(ii).method = method;
        records(ii).device = string(device);
        records(ii).fitSeconds = fitSeconds;
        records(ii).inferSeconds = inferSeconds;
        records(ii).scoreSeconds = scoreSeconds;
        records(ii).predictSeconds = predictSeconds;
        records(ii).scoreName = score.name;
        records(ii).scoreValue = score.value;
        records(ii).scorePerObservation = score.perObservation;
        records(ii).scoreIsExactLikelihood = score.isExactLikelihood;
        records(ii).scoreIsVariationalBound = score.isVariationalBound;
        records(ii).heldoutSimilarityToTruth = similarityTruth;
        records(ii).predictiveR2 = prediction.score.r2Constant;
        records(ii).predictiveMSE = prediction.score.mse;
        records(ii).predictiveLogDensity = prediction.predictiveLogDensity.value;
        records(ii).targetLeakageMaxAbsDifference = leakage;
        records(ii).observedPositiveControlChange = change;
        records(ii).frozenParametersUnchanged = frozen;
        records(ii).inferencePeakAllocatedBytes = peakBytes;
        records(ii).testLatent = latent;
    end
end

function writeJSON(file, value)
    fid = fopen(file, 'w');
    cleanup = onCleanup(@()fclose(fid));
    fprintf(fid, '%s\n', jsonencode(value, 'PrettyPrint', true));
end

