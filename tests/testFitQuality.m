function tests = testFitQuality
% Fit-quality checks, quality-gated refitting, CV gating and metric enforcement.
%   No optimizer is run: models are synthetic fixtures with known pathology
%   and native latents are injected, so each check is tested in isolation.
%   Authored for workstation execution.
    tests = functiontests(localfunctions);
end

%% Fixtures

function D = counts(nUnits, nTrials, nBins)
    stream = RandStream('mt19937ar', 'Seed', 7);
    D = cell(nTrials, 1);
    for k = 1:nTrials
        D{k} = randi(stream, [0 5], nUnits, nBins);
    end
end

function model = fixture(C, R, tau)
% A frequency-GPFA-shaped accepted model in untransformed, unscaled space.
    [nUnits, rank] = size(C);
    model = struct('schemaVersion', 2, 'method', 'GPFA_FREQUENCY', ...
        'options', struct('dimension', rank, 'binWidthMs', 10, 'transform', 'none', ...
            'smoothWidthMs', 0, 'minVarFraction', .01, 'seed', 1), ...
        'unitMask', true(nUnits, 1), 'unitIds', "u" + string((1:nUnits)'), ...
        'inputUnitIds', "u" + string((1:nUnits)'), 'mean', zeros(nUnits, 1), ...
        'scale', ones(nUnits, 1), 'loadings', C, ...
        'params', struct('C', C, 'R', diag(R(:)), 'd', zeros(nUnits, 1)), ...
        'orthTransform', eye(rank), 'orthLoadings', orth(C), ...
        'fitDiagnostics', struct('converged', true, 'timescaleMs', tau(:)', ...
            'objective', -100, 'iterations', 50, 'convergence', struct('schemaVersion', 1, ...
            'accepted', true, 'criterion', 'fixture', 'driver', 'NE-frequency-em-v1')));
end

function f = smoothLatents(rank)
% Native latents: slow sinusoids, one frequency per latent.
    f = @(~, D)cellfun(@(x)sin((1:rank)'*(2*pi*(1:size(x, 2))/size(x, 2)/2)), D, ...
        'UniformOutput', false);
end

function f = whiteSecondLatent(rank)
% Latent 2 is white noise; the others are smooth.
    f = @(model, D)cellfun(@(z)[z(1, :); randn(RandStream('mt19937ar', 'Seed', 3), 1, size(z, 2)); ...
        z(3:end, :)], feval(smoothLatents(rank), model, D), 'UniformOutput', false);
end

function C = spreadLoadings(nUnits, rank)
    stream = RandStream('mt19937ar', 'Seed', 11);
    C = 1+.1*randn(stream, nUnits, rank);
end

function q = judge(model, D, latentFunction, policy)
    if nargin < 4
        policy = embedding.fitQualityPolicy();
    end
    q = embedding.fitQuality(model, D, policy, struct('latentFunction', latentFunction));
end

%% Checks

function testSmoothDistributedModelPasses(t)
    D = counts(30, 25, 50);
    q = judge(fixture(spreadLoadings(30, 3), ones(30, 1), [100 150 200]), D, smoothLatents(3));
    t.verifyEqual(q.status, "pass", strjoin(q.reasons, ", "));
    t.verifyTrue(all(q.checks.applicable));
    t.verifyLessThan(max(q.latents.roughness), .05);
end

function testWhiteLatentFlagsRoughness(t)
    D = counts(30, 25, 50);
    q = judge(fixture(spreadLoadings(30, 3), ones(30, 1), [100 150 200]), D, whiteSecondLatent(3));
    t.verifyEqual(q.status, "flag");
    t.verifyTrue(ismember("latentRoughness", q.reasons));
    t.verifyGreaterThan(q.latents.roughness(2), .6);
end

function testSubBinTimescaleFlags(t)
    D = counts(30, 25, 50);
    q = judge(fixture(spreadLoadings(30, 3), ones(30, 1), [.9 150 200]), D, smoothLatents(3));
    t.verifyTrue(ismember("timescaleBelowFloor", q.reasons));
end

function testTimescaleExtractorReadsEveryBackend(t)
% One extractor: gamma for classical GPFA, stored ms for the other backends,
% in the unit of the bin width passed in.
    model = fixture(spreadLoadings(8, 2), ones(8, 1), [40 120]);
    t.verifyEqual(embedding.internal.gpTimescales(model, 10), [40 120]);
    t.verifyEqual(embedding.internal.gpTimescales(model, .01), [.04 .12], 'RelTol', 1e-15);
    model.params.gamma = [.25 .04];
    t.verifyEqual(embedding.internal.gpTimescales(model, 10), 10./sqrt([.25 .04]));
    t.verifyEqual(embedding.internal.gpTimescales(model.params, .01), .01./sqrt([.25 .04]));
    t.verifyEmpty(embedding.internal.gpTimescales(struct('params', struct('C', 1)), 10));
end

function testTimescaleBeyondWindowFlags(t)
    D = counts(30, 25, 50);  % 50 bins of 10 ms: a 500 ms window.
    q = judge(fixture(spreadLoadings(30, 3), ones(30, 1), [100 150 2000]), D, smoothLatents(3));
    t.verifyTrue(ismember("timescaleBeyondWindow", q.reasons));
end

function testSingleUnitLoadingFlags(t)
    D = counts(30, 25, 50);
    C = spreadLoadings(30, 3);
    C(:, 1) = 0;
    C(5, 1) = 3;
    q = judge(fixture(C, ones(30, 1), [100 150 200]), D, smoothLatents(3));
    t.verifyTrue(all(ismember(["loadingParticipation", "loadingTopShare"], q.reasons)));
    t.verifyEqual(q.latents.participationUnits(1), 1, 'AbsTol', 1e-12);
end

function testPrivateVarianceFloorFlags(t)
    D = counts(30, 25, 50);
    floorValue = .01*var(cat(2, D{:}), 0, 2);
    R = ones(30, 1);
    R(1:5) = floorValue(1:5);
    q = judge(fixture(spreadLoadings(30, 3), R, [100 150 200]), D, smoothLatents(3));
    t.verifyTrue(ismember("privateVarianceFloor", q.reasons));
    t.verifyEqual(nnz(q.units.atFloor), 5);
end

function testSupportFlags(t)
    D = counts(30, 10, 50);  % Fewer trials than default-v1 minTrials (20).
    q = judge(fixture(spreadLoadings(30, 3), ones(30, 1), [100 150 200]), D, smoothLatents(3));
    t.verifyTrue(ismember("trialSupport", q.reasons));
end

function testDisabledPolicyAndRejectedFitAreNotAssessed(t)
    D = counts(30, 25, 50);
    model = fixture(spreadLoadings(30, 3), ones(30, 1), [100 150 200]);
    q = judge(model, D, smoothLatents(3), embedding.fitQualityPolicy("none"));
    t.verifyEqual(q.status, "notAssessed");
    model.fitDiagnostics.converged = false;
    q = judge(model, D, smoothLatents(3));
    t.verifyEqual(q.status, "notAssessed");
    t.verifyTrue(startsWith(q.reasons(1), "fit_not_accepted"));
end

function testPolicyRejectsUnknownFieldsAndRecordsOverrides(t)
    t.verifyError(@()embedding.fitQualityPolicy(struct('noSuchField', 1)), 'embedding:QualityPolicy');
    p = embedding.fitQualityPolicy(struct('maxRoughness', .5));
    t.verifyEqual(p.name, "custom");
    t.verifyEqual(p.maxRoughness, .5);
    t.verifyEqual(p.refit.maxAttempts, embedding.fitQualityPolicy().refit.maxAttempts);
end

%% Agreement

function testLoadingAgreementIgnoresRotationAndScale(t)
    C = spreadLoadings(30, 3);
    a = fixture(C, ones(30, 1), [100 150 200]);
    stream = RandStream('mt19937ar', 'Seed', 5);
    [Q, ~] = qr(randn(stream, 3));
    b = fixture(C*Q*diag([2 .5 3]), ones(30, 1), [100 150 200]);
    agreement = embedding.loadingAgreement(a, b);
    t.verifyEqual(agreement.meanCos2, 1, 'AbsTol', 1e-10);
    c = fixture(randn(stream, 30, 3), ones(30, 1), [100 150 200]);
    t.verifyLessThan(embedding.loadingAgreement(a, c).meanCos2, .9);
end

%% Refit schedule

function testRefitChangesSeedUntilQualityPasses(t)
    D = counts(30, 25, 50);
    good = fixture(spreadLoadings(30, 3), ones(30, 1), [100 150 200]);
    bad = good;
    bad.params.C(:, 1) = 0;
    bad.params.C(5, 1) = 3;
    fitFunction = @(~, ~, q)pickModel(q.seed == 1, bad, good);
    [model, report] = embedding.fitWithQuality(D, 'GPFA_FREQUENCY', struct('seed', 1, 'binWidthMs', 10), ...
        struct('maxAttempts', 3, 'fitFunction', fitFunction, ...
        'qualityOptions', struct('latentFunction', smoothLatents(3))));
    t.verifyEqual(report.status, "passAfterRefit");
    t.verifyEqual(report.selectedAttempt, 2);
    t.verifyEqual(height(report.attempts), 2);  % Stops at the first pass.
    t.verifyEqual(report.attempts.seed(2), 1+embedding.fitQualityPolicy().refit.seedStride);
    t.verifyEqual(model.fitQuality.status, "pass");
end

function testTimescaleFloorIsAddedOnlyAfterTimescaleFailure(t)
    D = counts(30, 25, 50);
    good = fixture(spreadLoadings(30, 3), ones(30, 1), [100 150 200]);
    bad = fixture(spreadLoadings(30, 3), ones(30, 1), [.9 150 200]);
    fitFunction = @(~, ~, q)pickModel(q.gpfaBackend.minTimescaleMs == 0, bad, good);
    [~, report] = embedding.fitWithQuality(D, 'GPFA_FREQUENCY', struct('seed', 1, 'binWidthMs', 10), ...
        struct('maxAttempts', 2, 'fitFunction', fitFunction, ...
        'qualityOptions', struct('latentFunction', smoothLatents(3))));
    t.verifyEqual(report.attempts.timescaleFloor, [false; true]);
    t.verifyEqual(report.status, "passAfterRefit");
end

function testNoPassingAttemptReturnsFlaggedModel(t)
    D = counts(30, 25, 50);
    bad = fixture(spreadLoadings(30, 3), ones(30, 1), [100 150 200]);
    bad.params.C(:, 1) = 0;
    bad.params.C(5, 1) = 3;
    [model, report] = embedding.fitWithQuality(D, 'GPFA_FREQUENCY', struct('seed', 1, 'binWidthMs', 10), ...
        struct('maxAttempts', 2, 'fitFunction', @(~, ~, ~)bad, ...
        'qualityOptions', struct('latentFunction', smoothLatents(3))));
    t.verifyEqual(report.status, "flagged");
    t.verifyEqual(model.fitQuality.status, "flag");
end

function model = pickModel(useFirst, first, second)
    if useFirst
        model = first;
    else
        model = second;
    end
end

%% CV gating

function testSelectionRequiresEveryFoldToPassQuality(t)
    T = table([1;2;3], [3;3;3], [0;0;0], [3;3;3], [3;3;3], [1;2;3], [3;3;2], ...
        'VariableNames', {'dimension','nFolds','nFailed','nFitAccepted','nScored','meanScore','nQualityEligible'});
    t.verifyEqual(T.dimension(embedding.internal.cvSelect(T, "max", false)), 3);
    t.verifyEqual(T.dimension(embedding.internal.cvSelect(T, "max", true)), 2);
    t.verifyEqual(T.dimension(embedding.internal.cvSelect(T, "min", true)), 1);
end

function testCVGatePassesAndFailsOnFoldEvidence(t)
    D = counts(30, 25, 50);
    model = fixture(spreadLoadings(30, 3), ones(30, 1), [100 150 200]);
    model.fitQuality = judge(model, D, smoothLatents(3));
    cv = fakeCV(model, [3 3]);
    [gate, gated] = embedding.cvGate(cv, model);
    t.verifyEqual(gate.status, "pass", strjoin(gate.reasons, ", "));
    t.verifyTrue(gated.cvGate.usable);
    cv = fakeCV(model, [3 2]);
    gate = embedding.cvGate(cv, model);
    t.verifyEqual(gate.status, "fail");
    t.verifyTrue(ismember("cv_fold_quality_flagged", gate.reasons));
    cv = fakeCV(model, [3 3]);
    cv.score.direction = "min";  % now the larger rank scores worse than rank 1
    gate = embedding.cvGate(cv, model);
    t.verifyTrue(ismember("rank_scores_below_smallest_candidate", gate.reasons));
    t.verifyEqual(gate.status, "flag");
end

function testCVGateFailsWhenFullFitDisagreesWithFolds(t)
    D = counts(30, 25, 50);
    model = fixture(spreadLoadings(30, 3), ones(30, 1), [100 150 200]);
    model.fitQuality = judge(model, D, smoothLatents(3));
    other = fixture(randn(RandStream('mt19937ar', 'Seed', 9), 30, 3), ones(30, 1), [100 150 200]);
    cv = fakeCV(other, [3 3]);
    gate = embedding.cvGate(cv, model);
    t.verifyTrue(ismember("full_fit_disagrees_with_fold_models", gate.reasons));
end

function cv = fakeCV(foldModel, qualityPass)
% Two candidate ranks (1 and 3), three folds each; rank 3 scores higher.
    dims = [1; 3];
    method = string(foldModel.method);
    byDimension = table([method; method], [0; 0], dims, [3; 3], [0; 0], [3; 3], [3; 3], [3; 3], ...
        qualityPass(:), 3-qualityPass(:), qualityPass(:), [-2; -1], [.1; .1], false(2, 1), ...
        'VariableNames', {'method', 'outerFold', 'dimension', 'nFolds', 'nFailed', ...
        'nScored', 'nFitConverged', 'nFitAccepted', 'nQualityPass', 'nQualityFlag', ...
        'nQualityEligible', 'meanScore', 'sdScore', 'selected'});
    [dimension, fold] = ndgrid(dims, 1:3);
    score = -2+(dimension(:) == 3);
    summary = table(repmat(method, 6, 1), repmat("flat", 6, 1), dimension(:), fold(:), true(6, 1), ...
        repmat("ok", 6, 1), score, 'VariableNames', ...
        {'method', 'stage', 'dimension', 'fold', 'fitAccepted', 'inferenceStatus', 'score'});
    folds = cell(6, 1);
    for ii = 1:6
        folds{ii} = struct('method', method, 'dimension', summary.dimension(ii), 'fold', summary.fold(ii), ...
            'foldLoadings', struct());
        if summary.dimension(ii) == 3
            folds{ii}.foldLoadings = struct('unitIds', foldModel.unitIds, 'scale', foldModel.scale, ...
                'C', foldModel.params.C);
        end
    end
    cv = struct('design', "flat", 'methods', method, 'byDimension', byDimension, 'summary', summary, ...
        'folds', {folds}, 'selectedDimension', 3, 'score', struct('direction', "max"), ...
        'quality', struct('policy', embedding.fitQualityPolicy()));
end

%% Metric enforcement

function testMetricsRefuseFlaggedQualityAndFailedCVGate(t)
    model = fixture([1; 2], [1; 1], 100);
    meta = struct('AnimalID', "a", 'SessionID', "s", 'Phase', "Pre", 'Area', "A", ...
        'ConditionID', "task", 'TrialID', "t", 'coordinates', ...
        struct('name', 'explicit', 'units', 'a.u.', 'causal', false, 'supervision', 'none'), ...
        'preprocessing', struct(), 'model', model);
    z = {[0; 1; 2]};
    t.verifyTrue(metrics.evaluate(metrics.input(z, [0; 1; 2], meta), 'trajectoryLength').valid);
    meta.model.fitQuality = struct('status', "flag", 'reasons', "latentRoughness", ...
        'policy', embedding.fitQualityPolicy());
    r = metrics.evaluate(metrics.input(z, [0; 1; 2], meta), 'trajectoryLength');
    t.verifyEqual(r.status, "fitQualityFlagged");
    t.verifyFalse(r.valid);
    meta.model = model;
    meta.model.cvGate = struct('usable', false, 'reasons', "cv_fold_quality_flagged");
    r = metrics.evaluate(metrics.input(z, [0; 1; 2], meta), 'trajectoryLength');
    t.verifyEqual(r.status, "cvGateFailed");
end

%% Backend option

function testMinTimescaleOptionIsValidated(t)
    t.verifyEqual(embedding.options(struct(), "gpfaBackend").minTimescaleMs, 0);
    t.verifyError(@()embedding.options(struct('minTimescaleMs', -1), "gpfaBackend"), ?MException);
end
