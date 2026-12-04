function tests = testCrossValidation
% Properties of embedding.crossValidate that hold for every method and design.
    tests = functiontests(localfunctions);
end

function D = plantedFixture(nTrials, seed)
% Counts driven by a rank-2 latent; trials are independent.
    stream = RandStream('mt19937ar', 'Seed', seed);
    nUnits = 12;
    nBins = 25;
    W = randn(stream, nUnits, 2);
    D = cell(nTrials, 1);
    for k = 1:nTrials
        z = cumsum(randn(stream, 2, nBins), 2)/3;
        rate = max(8+2*W*z, 0.1);
        % Rounded Gaussian approximation of Poisson counts; no toolbox needed.
        D{k} = max(round(rate+sqrt(rate).*randn(stream, nUnits, nBins)), 0);
    end
end

function o = quiet(o)
% No quality refits or gating: these tests are about partitions and records.
    o.quality = struct('policy', "none");
end

function testTestTrialsNeverReachFitting(t)
    D = plantedFixture(12, 1);
    o = quiet(struct('folds', 3, 'innerFolds', 2, 'seed', 4, 'fitOptions', struct('tolerance', 1e-3)));
    a = embedding.crossValidate(D, ["PCA", "FA"], [1 2], o);
    changed = D;
    held = a.outerFoldId == 1;
    changed(held) = cellfun(@(x)x+50, changed(held), 'UniformOutput', false);
    b = embedding.crossValidate(changed, ["PCA", "FA"], [1 2], o);
    % Every record trained on outer training trials of fold 1 is unchanged.
    for k = find(a.summary.outerFold == 1 | (a.summary.stage == "outer" & a.summary.fold == 1))'
        t.verifyEqual(b.folds{k}.dimension, a.folds{k}.dimension);
        if a.summary.stage(k) == "inner"
            t.verifyEqual(b.summary.score(k), a.summary.score(k), 'AbsTol', 1e-12);
        else
            t.verifyEqual(b.folds{k}.model.mean, a.folds{k}.model.mean);
            t.verifyEqual(b.folds{k}.model.loadings, a.folds{k}.model.loadings);
        end
    end
    % Flat: corrupting fold 2's test trials leaves its fitted model unchanged.
    o.design = "flat";
    o.keepModels = true;
    a = embedding.crossValidate(D, "FA", 2, o);
    changed = D;
    held = a.outerFoldId == 2;
    changed(held) = cellfun(@(x)x*3, changed(held), 'UniformOutput', false);
    b = embedding.crossValidate(changed, "FA", 2, o);
    k = find(a.summary.fold == 2);
    t.verifyEqual(b.folds{k}.model.params.C, a.folds{k}.model.params.C);
end

function testInnerFoldsStayInsideOuterTraining(t)
    D = plantedFixture(15, 2);
    a = embedding.crossValidate(D, "PCA", [1 2], quiet(struct('folds', 3, 'innerFolds', 2, 'foldMode', 'random')));
    for k = 1:numel(a.folds)
        r = a.folds{k};
        t.verifyEmpty(intersect(r.trainTrialIdx, r.testTrialIdx));
        if r.stage == "inner"
            outerTrain = find(a.outerFoldId ~= r.outerFold);
            t.verifyTrue(all(ismember([r.trainTrialIdx; r.testTrialIdx], outerTrain)));
            t.verifyEqual(sort([r.trainTrialIdx; r.testTrialIdx]), outerTrain);
        else
            t.verifyEqual(r.testTrialIdx, find(a.outerFoldId == r.fold));
            t.verifyEqual(r.trainTrialIdx, find(a.outerFoldId ~= r.fold));
        end
    end
    t.verifyEqual(nnz(a.summary.stage == "outer"), 3);
    t.verifyEqual(nnz(a.summary.stage == "inner"), 3*2*2);
end

function testGroupsNeverCrossFolds(t)
    D = plantedFixture(16, 3);
    groups = repelem((1:8)', 2);
    for design = ["nested", "flat"]
        a = embedding.crossValidate(D, "PCA", 1, quiet(struct('design', design, 'folds', 4, ...
            'innerFolds', 2, 'groupIds', groups, 'foldMode', 'random')));
        for k = 1:numel(a.folds)
            r = a.folds{k};
            t.verifyEmpty(intersect(groups(r.trainTrialIdx), groups(r.testTrialIdx)));
        end
    end
    t.verifyError(@()embedding.crossValidate(D, "PCA", 1, struct('groupIds', groups, ...
        'outerFoldId', repmat((1:4)', 4, 1))), 'embedding:Folds');
end

function testSameSeedSameResult(t)
    D = plantedFixture(12, 4);
    o = quiet(struct('folds', 3, 'innerFolds', 2, 'seed', 9, 'foldMode', 'random', ...
        'fitOptions', struct('tolerance', 1e-3)));
    a = embedding.crossValidate(D, ["PCA", "FA"], [1 2], o);
    b = embedding.crossValidate(D, ["PCA", "FA"], [1 2], o);
    t.verifyEqual(b.summary, a.summary);
    t.verifyEqual(b.byDimension, a.byDimension);
    t.verifyEqual(b.selection, a.selection);
    o.seed = 10;
    c = embedding.crossValidate(D, ["PCA", "FA"], [1 2], o);
    t.verifyNotEqual(c.outerFoldId, a.outerFoldId);
    % One seed schedule for every method: same seed for the same fold.
    s = a.summary;
    t.verifyEqual(s.seed(s.method == "PCA"), s.seed(s.method == "FA"));
    t.verifyTrue(all(s.seed(s.stage == "inner") == 9+100*s.outerFold(s.stage == "inner")+s.fold(s.stage == "inner")));
    t.verifyTrue(all(s.seed(s.stage == "outer") == 9+100*s.fold(s.stage == "outer")));
end

function testSelectionRule(t)
    rows = @(d, failed, accepted, scored, eligible, score) table(d(:), 3*ones(numel(d), 1), failed(:), ...
        accepted(:), scored(:), eligible(:), score(:), 'VariableNames', ...
        {'dimension', 'nFolds', 'nFailed', 'nFitAccepted', 'nScored', 'nQualityEligible', 'meanScore'});
    % Direction comes from the score: min for losses, max for likelihoods.
    T = rows(1:3, [0 0 0], [3 3 3], [3 3 3], [3 3 3], [3 1 2]);
    t.verifyEqual(embedding.internal.cvSelect(T, "min", false), 2);
    t.verifyEqual(embedding.internal.cvSelect(T, "max", false), 1);
    % A failed, rejected or unscored fold makes a dimension ineligible.
    t.verifyEqual(embedding.internal.cvSelect(rows(1:3, [0 1 0], [3 3 3], [3 3 3], [3 3 3], [3 1 2]), "min", false), 3);
    t.verifyEqual(embedding.internal.cvSelect(rows(1:3, [0 0 0], [3 2 3], [3 3 3], [3 3 3], [3 1 2]), "min", false), 3);
    t.verifyEqual(embedding.internal.cvSelect(rows(1:3, [0 0 0], [3 3 3], [3 2 3], [3 3 3], [3 1 2]), "min", false), 3);
    t.verifyEqual(embedding.internal.cvSelect(rows(1:3, [0 0 0], [3 3 3], [3 3 3], [3 3 3], [NaN 1 2]), "max", false), 3);
    % Quality gating applies only when asked.
    Q = rows(1:3, [0 0 0], [3 3 3], [3 3 3], [3 2 3], [3 1 2]);
    t.verifyEqual(embedding.internal.cvSelect(Q, "min", false), 2);
    t.verifyEqual(embedding.internal.cvSelect(Q, "min", true), 3);
    % Ties go to the smaller dimension, wherever it sits in the table.
    t.verifyEqual(embedding.internal.cvSelect(rows([3 1 2], [0 0 0], [3 3 3], [3 3 3], [3 3 3], [1 1 2]), "min", false), 2);
    % Nothing eligible selects nothing.
    t.verifyEqual(embedding.internal.cvSelect(rows(1:2, [1 1], [3 3], [3 3], [3 3], [1 2]), "max", true), 0);
end

function testRecordsHaveOneSchema(t)
    D = plantedFixture(9, 5);
    o = struct('design', "flat", 'folds', 3, 'fitOptions', struct('tolerance', 1e-3, 'maxIterations', 30));
    a = embedding.crossValidate(D, ["PCA", "FA", "GPFA"], [1 99], o);
    names = fieldnames(a.folds{1});
    for k = 2:numel(a.folds)
        t.verifyEqual(fieldnames(a.folds{k}), names);
    end
    % The impossible dimension fails visibly in every fold and is never selected.
    t.verifyTrue(all(a.byDimension.nFailed(a.byDimension.dimension == 99) == 3));
    t.verifyFalse(any(a.byDimension.selected(a.byDimension.dimension == 99)));
    t.verifyTrue(all(strlength(a.summary.error(a.summary.dimension == 99)) > 0));
    % PCA has no applicable quality checks; FA and GPFA are assessed.
    t.verifyTrue(all(a.summary.qualityStatus(a.summary.method == "PCA" & a.summary.dimension == 1) == "notApplicable"));
    t.verifyTrue(all(ismember(a.summary.qualityStatus(a.summary.method ~= "PCA" & a.summary.dimension == 1), ...
        ["pass", "flag"])));
end

function testComparisonAcrossMethodsUsesScoreMetadata(t)
    D = plantedFixture(12, 6);
    o = quiet(struct('design', "flat", 'folds', 3, 'score', "trialScore", ...
        'fitOptions', struct('tolerance', 1e-3)));
    within = embedding.crossValidate(D, ["PCA", "FA"], 1:3, o);
    t.verifyEqual(sort(within.selection.group), ["FA"; "PCA"]);
    t.verifyTrue(all(within.score.byMethod.comparable));
    o.compareAcrossMethods = true;
    across = embedding.crossValidate(D, ["PCA", "FA"], 1:3, o);
    t.verifyEqual(across.selection.group, "PCA+FA");
    t.verifyEqual(height(across.selection), 1);
    pooled = across.byDimension;
    best = max(pooled.meanScore(pooled.nFailed == 0));
    t.verifyEqual(across.selection.meanScore, best);
end

function testPlantedRankIsRecovered(t)
% Rank-2 Gaussian factor data, rounded at a scale where quantization noise
% (variance 1/12) is negligible. Each model recovers the rank when the data
% follow its noise model: FA with unit-specific noise, PPCA with isotropic
% noise. (Under unit-specific noise PPCA rightly spends extra dimensions on
% the unequal variances.)
    o = quiet(struct('design', "flat", 'folds', 4, 'score', "trialScore", ...
        'fitOptions', struct('transform', 'none', 'tolerance', 1e-6, 'faMaxIterations', 2000)));
    fa = embedding.crossValidate(factorCounts(5+10*rand(RandStream('mt19937ar', 'Seed', 8), 12, 1)), ...
        "FA", 1:5, o);
    t.verifyEqual(fa.selectedDimension, 2, evalc('disp(fa.byDimension)'));
    ppca = embedding.crossValidate(factorCounts(10*ones(12, 1)), "PCA", 1:5, o);
    t.verifyEqual(ppca.selectedDimension, 2, evalc('disp(ppca.byDimension)'));
end

function D = factorCounts(noise)
% 40 trials of 12 units x 25 bins: 200 + W z + noise.*e, rank-2 W, rounded.
    stream = RandStream('mt19937ar', 'Seed', 7);
    W = 20*randn(stream, 12, 2);
    D = cell(40, 1);
    for k = 1:numel(D)
        D{k} = round(200+W*randn(stream, 2, 25)+noise.*randn(stream, 12, 25));
    end
end
