function tests = testEmbedding
    tests = functiontests(localfunctions);
end
function D = fixture()
    stream = RandStream('mt19937ar', 'Seed', 413);
    D = cell(12, 1);
    t = linspace(0, 2*pi, 24);
    for j = 1:numel(D)
        drive = sin(t+0.1*randn(stream));
        a = 0.6+(0.1:0.15:1)'*(1+drive);
        % Inverse-CDF-free reproducible integer counts using Bernoulli sums.
        D{j} = zeros(7, 24);
        for k = 1:8
            D{j} = D{j}+(rand(stream, 7, 24) < min(a/8, 0.9));
        end
    end
end
function testPcaProjectionAndBatch(t)
    D = fixture();
    [m, r] = embedding.fit(D, 'PCA', struct('dimension', 3, 'standardize', true));
    Y = embedding.transform(D, m);
    t.verifyEqual(r.latent{1}, m.loadings'*(Y{1}-m.observationMean), 'AbsTol', 1e-10);
    a = embedding.infer(m, D(1));
    b = embedding.infer(m, [D(1);{D{2}+50}]);
    t.verifyEqual(a.latent{1}, b.latent{1}, 'AbsTol', 1e-12);
    t.verifyEqual(m.cumulativeVariance(end), 1, 'AbsTol', 1e-12);
    t.verifyGreaterThanOrEqual(diff(m.cumulativeVariance), zeros(numel(m.cumulativeVariance)-1, 1));
end
function testNoSyntheticUnitsAndRng(t)
    D = fixture();
    D = cellfun(@(x)[x;zeros(1, size(x, 2))], D, 'UniformOutput', false);
    rng(34);
    before = rng;
    m = embedding.fit(D, 'FA', struct('dimension', 2, 'maxIterations', 80, 'faMaxIterations', 100, ...
        'tolerance', 1e-3));
    t.verifyEqual(rng, before);
    t.verifyFalse(m.unitMask(end));
    t.verifyEqual(numel(m.unitIds), 7);
end
function testGpfaPosterior(t)
    D = fixture();
    p = struct('dimension', 2, 'maxIterations', 70, 'faMaxIterations', 100, 'tolerance', 1e-4, 'nStarts', 2);
    [m, r] = embedding.fit(D, 'GPFA', p);
    t.verifyTrue(isfinite(m.fitDiagnostics.finalLogLikelihood));
    t.verifyEqual(m.params.C*r.nativeLatent{1}, m.orthLoadings*r.latent{1}, 'AbsTol', 1e-8);
    Y = embedding.transform(D(1), m);
    T = size(Y{1}, 2);
    [K, ~, ~] = embedding.GPFA.core_gpfa.make_K_big(m.params, T);
    A = kron(eye(T), m.params.C);
    R = kron(eye(T), m.params.R);
    y = Y{1}-m.params.d;
    S = A*K*A'+R;
    z = reshape(K*A'*(S\y(:)), 2, T);
    t.verifyEqual(r.nativeLatent{1}, z, 'AbsTol', 1e-7);
    V = K-K*A'*(S\(A*K));
    for j = 1:T
        ix = (j-1)*2+(1:2);
        t.verifyEqual(r.posteriorCovariance{1}(:, :, j), m.orthTransform*V(ix, ix)*m.orthTransform', ...
            'AbsTol', 1e-7);
    end
end
function testUnequalTrialLengths(t)
    D = fixture();
    D{2} = D{2}(:, 1:17);
    D{4} = D{4}(:, 1:20);
    [m, a] = embedding.fit(D, 'GPFA', struct('dimension', 2, 'maxIterations', 45, 'faMaxIterations', 100, ...
        'tolerance', 1e-3));
    b = embedding.infer(m, D(2));
    t.verifyEqual(a.latent{2}, b.latent{1}, 'AbsTol', 1e-9);
    t.verifySize(a.latent{4}, [2 20]);
end
function testMaskedPrediction(t)
    D = fixture();
    changed = D(1:2);
    changed{1}(2, :) = 100;
    changed{2}(2, :) = 0;
    for method = ["PCA", "FA", "GPFA"]
        m = embedding.fit(D(3:end), method, struct('dimension', 2, 'maxIterations', 50, ...
            'faMaxIterations', 100, 'tolerance', 1e-3));
        mask = true(7, 1);
        mask(2) = false;
        a = embedding.infer(m, D(1:2), mask);
        b = embedding.infer(m, changed, mask);
        t.verifyEqual(a.latent, b.latent, 'AbsTol', 1e-10);
        t.verifyEqual(a.prediction, b.prediction, 'AbsTol', 1e-10);
    end
end
function testPpcaNoiseAndLikelihood(t)
    % sigma2 is the mean discarded ML eigenvalue; the density is a direct Gaussian.
    D = fixture();
    m = embedding.fit(D(1:9), 'PCA', struct('dimension', 2));
    Y = embedding.transform(D(1:9), m);
    y = cat(2, Y{:});
    lambda = sort(eig(cov(y', 1)), 'descend');
    t.verifyEqual(m.ppca.unflooredNoiseVariance, mean(lambda(3:end)), 'RelTol', 1e-10);
    t.verifyEqual(m.ppca.noiseVariance, max(mean(lambda(3:end)), m.ppca.noiseFloor), 'RelTol', 1e-12);
    t.verifyEqual(m.ppca.noiseFloor, 0.01*mean(lambda), 'RelTol', 1e-10);
    t.verifyEqual(m.params.C*m.params.C', ...
        m.loadings*diag(max(lambda(1:2)-m.ppca.noiseVariance, 0))*m.loadings', 'AbsTol', 1e-10);
    test = embedding.transform(D(10:12), m);
    x = cat(2, test{:});
    S = m.params.C*m.params.C'+m.params.R;
    z = chol(S, 'lower')\(x-m.params.d);
    direct = -0.5*(numel(x)*log(2*pi)+size(x, 2)*log(det(S))+sum(z.^2, 'all'));
    s = embedding.scoreTrials(m, D(10:12));
    t.verifyEqual(s.value, direct, 'RelTol', 1e-10);
    t.verifyEqual(s.name, "heldout_ppca_log_likelihood");
    t.verifyTrue(s.isExactLikelihood);
    t.verifyEqual(embedding.fitQuality(m, D(1:9)).status, "notAssessed");
    smooth = embedding.fit(D(1:9), 'PCA', struct('dimension', 2, 'smoothWidthMs', 40));
    t.verifyError(@()embedding.scoreTrials(smooth, D(10:12)), 'embedding:UnsupportedScore');
end
function testStaticMaskedPrediction(t)
    % One Gaussian conditional for PCA and FA; leave-one-out is a mask configuration.
    D = fixture();
    for method = ["PCA", "FA"]
        m = embedding.fit(D(1:9), method, struct('dimension', 2, 'faMaxIterations', 100, 'tolerance', 1e-3));
        Y = embedding.transform(D(10:12), m);
        S = m.params.C*m.params.C'+m.params.R;
        target = 3;
        others = setdiff(1:7, target);
        expected = m.params.d(target)+S(target, others)/S(others, others)*(Y{1}(others, :)-m.params.d(others));
        expected = expected*m.scale(target)+m.mean(target);
        one = embedding.predictUnits(m, D(10:12), target);
        t.verifyEqual(one.trials{1}, expected, 'AbsTol', 1e-10);
        each = embedding.predictUnits(m, D(10:12), "each");
        t.verifyEqual(each.trials{1}(target, :), expected, 'AbsTol', 1e-10);
        grouped = embedding.predictUnits(m, D(10:12), num2cell(1:7));
        t.verifyEqual(grouped.trials, each.trials, 'AbsTol', 1e-12);
        changed = D(10:12);
        changed{1}(target, :) = 100;
        leak = embedding.predictUnits(m, changed, target);
        t.verifyEqual(leak.trials{1}, one.trials{1}, 'AbsTol', 1e-10);
        t.verifyTrue(each.predictiveLogDensity.available);
    end
    t.verifyError(@()embedding.predictUnits(m, D(10:12), {1, [1 2]}), 'embedding:PredictionUnits');
end
function testGpfaRejectsPresmoothing(t)
    t.verifyError(@()embedding.fit(fixture(), 'GPFA', struct('smoothWidthMs', 20)), 'embedding:Presmoothing');
end
function testUnitOrder(t)
    D = fixture();
    m = embedding.fit(D, 'PCA', struct('dimension', 2));
    t.verifyError(@()embedding.infer(m, D, [], flip(m.inputUnitIds)), 'embedding:UnitOrder');
end
function testClassPersistence(t)
    D = fixture();
    p = struct('binWidthMs', 20, 'dimension', 2, 'smoothWidthMs', 0, 'maxIterations', 60, ...
        'faMaxIterations', 100, 'tolerance', 1e-3);
    ne = NeuralEmbedding(D, 'fs', 50, 'time', (0:23)/50, 'area', repmat("PM", 1, 7), ...
        'condition', repmat("task", 1, 12), 'fitOptions', p);
    raw = ne.P;
    ne.PreKern = 40;
    t.verifyEqual(ne.P, raw);
    ne.findEmbedding('GPFA');
    before = ne.E;
    model = ne.Model;
    filename = [tempname '.mat']; cleanup = onCleanup(@()delete(filename));  %#ok<NASGU>
    save(filename, 'ne');
    loaded = load(filename, 'ne');
    t.verifyEqual(loaded.ne.E, before, 'AbsTol', 1e-12);
    t.verifyEqual(loaded.ne.Model, model);
    t.verifyEqual(ne.TrialTime{1}, (0:23)/50, 'AbsTol', 1e-12);
end
function testDistinctTrialMasks(t)
    D = fixture();
    ne = NeuralEmbedding(D, 'fs', 50, 'area', repmat("PM", 1, 7), ...
        'condition', repmat("task", 1, 12));
    masks = repmat({true(1, 24)}, 12, 1);
    masks{2}(1:4) = false;
    ne.tMask = masks;
    t.verifyEqual(size(ne.P{1}, 2), 24);
    t.verifyEqual(size(ne.P{2}, 2), 20);
end
function testExtendedInferenceAndBinning(t)
    D = fixture();
    ne = NeuralEmbedding(D, 'fs', 100, 'time', (0:23)/100, ...
        'area', repmat("PM", 1, 7), 'condition', repmat("task", 1, 12), ...
        'fitOptions', struct('binWidthMs', 20, 'dimension', 2));
    expected = D{1}(:, 1:2:end)+D{1}(:, 2:2:end);
    t.verifyEqual(ne.P{1}, expected);
    mask = false(1, 24);
    mask(5:20) = true;
    ne.tMask = mask;
    ne.Reproject = true;
    ne.findEmbedding('PCA');
    t.verifySize(ne.E{1}, [2 12]);
    t.verifyEqual(ne.TrialTime{1}, (.005:.02:.225), 'AbsTol', 1e-12);
    r = embedding.infer(ne.Model{1}, {expected});
    t.verifyEqual(ne.E{1}, r.latent{1}, 'AbsTol', 1e-10);
end
function testGainAndRotationControls(t)
    D = fixture();
    p = struct('dimension', 3, 'transform', 'none');
    m = embedding.fit(D, 'PCA', p);
    scaled = embedding.fit(cellfun(@(x)3*x, D, 'UniformOutput', false), 'PCA', p);
    t.verifyEqual(m.cumulativeVariance, scaled.cumulativeVariance, 'AbsTol', 1e-10);
    t.verifyEqual(m.loadings*m.loadings', scaled.loadings*scaled.loadings', 'AbsTol', 1e-10);
    t.verifyEqual(scaled.spectrum, 9*m.spectrum, 'AbsTol', 1e-10);
end
function testPR(t)
    p = diagnostics.options('participationRatio');
    p.input = 'covariance';
    t.verifyEqual(diagnostics.ParticipationRatio(eye(5), p), 5, 'AbsTol', 1e-12);
    t.verifyEqual(diagnostics.ParticipationRatio(diag([4 0 0]), p), 1, 'AbsTol', 1e-12);
    t.verifyTrue(isnan(diagnostics.ParticipationRatio(zeros(5), p)));
    C = [2 .4;.4 1];
    Q = [cos(.3) -sin(.3);sin(.3) cos(.3)];
    a = diagnostics.ParticipationRatio(C, p);
    t.verifyEqual(diagnostics.ParticipationRatio(Q*C*Q', p), a, 'AbsTol', 1e-12);
    t.verifyEqual(diagnostics.ParticipationRatio(C*1e-200, p), a, 'AbsTol', 1e-12);
    t.verifyError(@()diagnostics.ParticipationRatio(diag([1 -1]), p), 'diagnostics:Covariance');
end
function testParallelAnalysis(t)
    D = fixture();
    p = diagnostics.options('parallelAnalysis');
    p.nShuffle = 12;
    rng(54);
    before = rng;
    a = diagnostics.ParallelAnalysis(D, p);
    t.verifyEqual(rng, before);
    pool = gcp('nocreate');
    if isempty(pool)
        pool = parpool('Processes', 2);
        own = true;
    else
        own = false;
    end
    if own, cleanup = onCleanup(@()delete(pool)); end  %#ok<NASGU>
    p.useParallel = true;
    b = diagnostics.ParallelAnalysis(D, p);
    t.verifyEqual(a.null_eig, b.null_eig, 'AbsTol', 1e-12);
    opts = struct('design', "flat", 'folds', 2);
    serial = embedding.crossValidate(D, 'PCA', [1 2], opts);
    % The task runner admits tasks against host RAM; supply it, as the other
    % cohort tests do, so the test does not depend on momentary free memory.
    opts.execution = struct('ExecutionMode', 'cohort', 'AvailableRAMBytes', 8*1024^3);
    parallel = embedding.crossValidate(D, 'PCA', [1 2], opts);
    t.verifyEqual(serial.summary.score, parallel.summary.score, 'AbsTol', 1e-12);
    t.verifyEqual(serial.selectedDimension, parallel.selectedDimension);
    p.useParallel = false;
    p.null = 'trialShuffle';
    b = diagnostics.ParallelAnalysis(D, p);
    t.verifySize(b.null_eig, [7 12]);
end
function testFoldsAndNestedCV(t)
    D = fixture();
    groups = repelem(1:6, 2)';
    id = embedding.folds(12, 3, 1, 'blocked', groups);
    t.verifyEqual(id(1:2:end), id(2:2:end));
    o = struct('folds', 3, 'innerFolds', 2, 'fitOptions', struct('dimension', 1), ...
        'groupIds', groups, 'foldMode', 'blocked');
    r = embedding.crossValidate(D, "PCA", [1 2], o);
    t.verifyTrue(all(isfinite(r.summary.mse)), strjoin(r.summary.error));
    t.verifyTrue(all(ismember(r.summary.dimension, [1 2])));
    t.verifyEqual(nnz(r.summary.stage == "outer"), 3);
end
function testTemporalNullCalibration(t)
% Calibration fixture, not a universal type-I guarantee for event-locked data.
    stream = RandStream('mt19937ar', 'Seed', 6201);
    selected = zeros(24, 1);
    p = diagnostics.options('parallelAnalysis');
    p.nShuffle = 99;
    for rep = 1:numel(selected)
        X = cell(16, 1);
        for j = 1:numel(X)
            a = filter(1, [1 -.8], randn(stream, 8, 114), [], 2);
            X{j} = a(:, 51:end);
        end
        p.seed = rep;
        r = diagnostics.ParallelAnalysis(X, p);
        selected(rep) = r.recommended_dim;
    end
    fprintf('Independent AR(1) calibration: %d / %d retained any component.\n', sum(selected > 0), ...
        numel(selected));
    t.verifyLessThanOrEqual(sum(selected > 0), 6);  % gross anti-conservatism regression
    % Two strong independent shared processes over disjoint neuron groups.
    for j = 1:numel(X)
        z = filter(1, [1 -.8], randn(stream, 2, 114), [], 2);
        z = z(:, 51:end);
        X{j} = [ones(4, 1)*z(1, :);ones(4, 1)*z(2, :)]+.1*randn(stream, 8, 64);
    end
    r = diagnostics.ParallelAnalysis(X, p);
    t.verifyEqual(r.recommended_dim, 2);
end
function testBinningSilentUnits(t)
    [D, time] = datareader.binSpikes({[0 .01 .02 .04], []}, 0, [0 .04], 20);
    t.verifyEqual(D{1}, [2 1;0 0]);
    t.verifyEqual(time, [.01 .03], 'AbsTol', 1e-12);
    [D, ids] = NeuralEmbedding.makeSparseTrain([0 .01 .02 .04], [1 1 1 1], 0, [0 .04], .02, [1 2]);
    t.verifyEqual(full(D{1}), [2 1;0 0]);
    t.verifyEqual(ids, ["1";"2"]);
end
