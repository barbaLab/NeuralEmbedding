function tests = testGPFAInference
% Frozen-model inference, scoring, leave-unit-out prediction and CV for the
% native frequency backend. Python backends are covered by the optional
% integration runner and python/tests, since the core suite needs no Python.
    tests = functiontests(localfunctions);
end

function setupOnce(t)
    t.TestData.oldPath = path;
    addpath(fullfile(fileparts(mfilename('fullpath')), 'fixtures'));
    [D, ~, p] = gpfaBackendFixture(14, 8, 40, 3);
    p.maxIterations = 60;
    p.unitIds = "unit"+(1:14);
    t.TestData.D = D;
    t.TestData.p = p;
    t.TestData.model = embedding.fit(D(1:5), 'GPFA_FREQUENCY', p);
    t.TestData.test = D(6:8);
end

function teardownOnce(t)
    path(t.TestData.oldPath);
end

function testHeldoutInferenceFreezesModelAndNeverRefits(t)
    m = t.TestData.model;
    before = performance.hash(m);
    profile('on');
    cleanup = onCleanup(@()profile('off'));
    out = embedding.infer(m, t.TestData.test, [], t.TestData.p.unitIds);
    profile('off');
    names = string({profile('info').FunctionTable.FunctionName});
    t.verifyFalse(any(contains(names, ["em_mdlag_freq", "frequencyEM"]), 'all'), ...
        'Inference re-entered parameter fitting.');
    t.verifyEqual(performance.hash(m), before);
    t.verifyEqual(cellfun(@(x)size(x, 2), out.latent), [40; 40; 40]);
    t.verifyEqual(size(out.latent{1}, 1), 3);
    t.verifyTrue(all(isfinite(cat(2, out.latent{:})), 'all') && isreal(cat(2, out.latent{:})));
    t.verifyEqual(m.backendInfo.trialCount, 5);
end

function testTargetUnitsNeverEnterInferenceAndObservedUnitsDo(t)
    m = t.TestData.model;
    test = t.TestData.test;
    target = false(14, 1); target([2 5 9]) = true;
    base = embedding.infer(m, test, ~target);
    altered = test;
    for k = 1:numel(altered)
        altered{k}(target, :) = altered{k}(target, :)+500;
    end
    leaked = embedding.infer(m, altered, ~target);
    t.verifyEqual(leaked.latent, base.latent, 'AbsTol', 1e-12);
    t.verifyEqual(leaked.prediction, base.prediction, 'AbsTol', 1e-12);
    % Positive control: perturbing observed units must change the latents.
    moved = test;
    moved{1}(1, :) = moved{1}(1, :)+500;
    t.verifyGreaterThan(max(abs(embedding.infer(m, moved, ~target).latent{1}-base.latent{1}), [], 'all'), 1e-3);
end

function testMaskedLatentsStayInFittedCoordinates(t)
    m = t.TestData.model;
    full = embedding.infer(m, t.TestData.test);
    partial = embedding.infer(m, t.TestData.test, [true(13, 1); false]);
    % Dropping one of 14 units must not rotate or rescale the trajectory axes.
    t.verifyGreaterThan(corr(full.latent{1}(:), partial.latent{1}(:)), .9);
    t.verifyEqual(size(partial.prediction{1}), size(full.prediction{1}));
end

function testScoreSemanticsAndNoRefit(t)
    m = t.TestData.model;
    s = embedding.scoreTrials(m, t.TestData.test);
    t.verifyTrue(isfinite(s.value) && s.higherIsBetter);
    t.verifyFalse(s.isExactLikelihood);
    t.verifyFalse(s.isVariationalBound);
    t.verifyMatches(s.name, "plugin");
    t.verifyEqual(s.nObservedUnits, 14);
    t.verifyEqual(s.perObservation, s.value/(14*120), 'RelTol', 1e-12);
    observedOnly = embedding.scoreTrials(m, t.TestData.test, [true(7, 1); false(7, 1)]);
    t.verifyEqual(observedOnly.nObservedUnits, 7);
    t.verifyNotEqual(observedOnly.value, s.value);
    t.verifyError(@()embedding.scoreTrials(m, t.TestData.test, [], struct('Inference', struct('inferMaxSteps', 5))), ...
        'embedding:InferOptions');
end

function testPredictUnitsIsPredictiveAndLeakFree(t)
    m = t.TestData.model;
    test = t.TestData.test;
    pred = embedding.predictUnits(m, test, [3 8 12]);
    t.verifyTrue(pred.isPredictiveScore);
    t.verifyEqual(pred.targetUnitIdx, [3; 8; 12]);
    t.verifyEqual(pred.nTargetUnits, 3);
    t.verifyEqual(pred.nObservedUnits, 11);
    t.verifyEmpty(intersect(pred.observedUnitIdx, pred.targetUnitIdx));
    t.verifyEqual(pred.inferenceType, "posterior-from-observed-units-only");
    t.verifyEqual(size(pred.trials{1}), [3 40]);
    t.verifyTrue(isfinite(pred.score.mse) && isfinite(pred.score.r2Constant));
    t.verifyTrue(pred.predictiveLogDensity.available);
    t.verifyTrue(isfinite(pred.predictiveLogDensity.value));
    altered = test;
    for k = 1:numel(altered)
        altered{k}([3 8 12], :) = 0;
    end
    again = embedding.predictUnits(m, altered, [3 8 12], struct('LogDensity', false));
    t.verifyEqual(again.trials, pred.trials, 'AbsTol', 1e-12);
    t.verifyEqual(again.latent, pred.latent, 'AbsTol', 1e-12);
    t.verifyError(@()embedding.predictUnits(m, test, 1:14), 'embedding:PredictionUnits');
end

function testCrossValidationModesKeepFailuresVisible(t)
    D = t.TestData.D;
    opts = struct('design', "flat", 'folds', 3, 'seed', 3, 'score', "trialScore", ...
        'fitOptions', struct('transform', 'none', 'maxIterations', 40), 'trialIds', "t"+(1:8));
    scored = embedding.crossValidate(D, 'GPFA_FREQUENCY', [2 3 99], opts);
    t.verifyEqual(height(scored.byDimension), 3);
    t.verifyEqual(scored.byDimension.nFailed(scored.byDimension.dimension == 99), 3);
    eligible = scored.byDimension.nFailed == 0 & scored.byDimension.nFitAccepted == opts.folds & ...
        scored.byDimension.nScored == opts.folds & scored.byDimension.nQualityEligible == opts.folds;
    t.verifyEqual(isfinite(scored.selectedDimension), any(eligible));
    t.verifyFalse(scored.byDimension.selected(scored.byDimension.dimension == 99));
    if any(eligible)
        t.verifyEqual(scored.selectedDimension, scored.byDimension.dimension(scored.byDimension.selected));
    end
    for ii = 1:numel(scored.folds)
        r = scored.folds{ii};
        t.verifyEmpty(intersect(r.trainTrialIdx, r.testTrialIdx));
        t.verifyEqual(numel(r.trainTrialIdx)+numel(r.testTrialIdx), 8);
        t.verifyEqual(r.testTrialIds, "t"+r.testTrialIdx);
        if ~r.fitAccepted
            t.verifyTrue(isnan(r.score));
            t.verifyEqual(r.inferenceStatus, "not run");
        end
    end
    definition = scored.score.byMethod;
    if strlength(definition.scoreName) > 0
        t.verifyFalse(definition.isExactLikelihood);
        t.verifyFalse(definition.comparable);  % a plug-in score selects within its method only
    end
    opts.score = "prediction";
    opts.targets = .2;
    unit = embedding.crossValidate(D, 'GPFA_FREQUENCY', [2 3], opts);
    completed = unit.summary.fitAccepted & unit.summary.inferenceStatus == "ok";
    t.verifyTrue(all(isfinite(unit.summary.r2Constant(completed))));
    t.verifyTrue(all(isnan(unit.summary.r2Constant(~completed))));
    if unit.folds{1}.fitAccepted && unit.folds{2}.fitAccepted
        t.verifyTrue(unit.folds{1}.isPredictiveScore);
        % Records run dimensions within fold 1 first: same targets for both dimensions.
        t.verifyEqual([unit.folds{1}.fold unit.folds{2}.fold], [1 1]);
        t.verifyEqual(unit.folds{1}.targetUnitIdx, unit.folds{2}.targetUnitIdx);
    end
end

function testLatentInferenceModeIsNotAPredictiveScore(t)
    D = t.TestData.D;
    opts = struct('design', "flat", 'folds', 2, 'seed', 5, 'evaluation', "latentInference", ...
        'foldMode', 'random', 'fitOptions', struct('transform', 'none', 'maxIterations', 30));
    result = embedding.crossValidate(D, 'GPFA_FREQUENCY', 3, opts);
    for ii = 1:numel(result.folds)
        r = result.folds{ii};
        t.verifyFalse(r.isPredictiveScore);
        if ~r.fitAccepted
            t.verifyEqual(r.inferenceStatus, "not run");
            t.verifyEmpty(r.latent);
            continue;
        end
        t.verifyEqual(r.inferenceType, "posterior-from-all-test-units");
        t.verifyEqual(numel(r.latent), numel(r.testTrialIdx));
        t.verifyEqual(size(r.latent{1}), [3 40]);
        t.verifyTrue(isnan(r.score));
    end
    t.verifyTrue(isnan(result.selectedDimension));
    t.verifyEmpty(result.selection);
    t.verifyError(@()embedding.crossValidate(D, 'GPFA_FREQUENCY', 3, rmfield(opts, 'design')), ...
        'embedding:CVOptions');
end
