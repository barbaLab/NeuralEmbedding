function tests = testGPFABackends
% Core adapter/native tests need no optional Python installation.
    tests = functiontests(localfunctions);
end

function setupOnce(t)
    t.TestData.oldPath = path;
    addpath(fullfile(fileparts(mfilename('fullpath')), 'fixtures'));
end

function teardownOnce(t)
    path(t.TestData.oldPath);
end

function testMethodOptions(t)
    p = embedding.options();
    t.verifyEqual(p.gpfaBackend.precision, 'float64');
    t.verifyTrue(all(ismember({'GPFA_BLOCKINV', 'GPFA_MGPLVM', 'GPFA_FREQUENCY'}, embedding.methods())));
    t.verifyError(@()embedding.options(struct('gpfaBackend', struct('misspelled', 1))), 'embedding:BackendOptions');
    t.verifyError(@()embedding.options(struct('device', 'other'), "gpfaBackend"), 'embedding:BackendOptions');
end

function testTrialAndRankGuards(t)
    [D, ~, p] = gpfaBackendFixture(8, 3, 30, 2);
    D{2} = D{2}(:, 1:23);
    for method = ["GPFA_MGPLVM", "GPFA_FREQUENCY"]
        t.verifyError(@()embedding.fit(D, method, p), 'embedding:UnequalTrials');
    end
    lengths = embedding.internal.gpfaTrialContract(D, 'GPFA_BLOCKINV');
    t.verifyEqual(lengths, [30; 23; 30]);
    D{2} = D{2}(1:7, :);
    t.verifyError(@()embedding.fit(D, 'GPFA_FREQUENCY', p), 'datareader:TrialSize');
    t.verifyError(@()embedding.fit({zeros(8, 30)}, 'GPFA_FREQUENCY', p), 'embedding:Rank');
end

function testUnsupportedOptions(t)
    [D, ~, p] = gpfaBackendFixture(8, 3, 30, 2);
    p.nStarts = 2;
    t.verifyError(@()embedding.fit(D, 'GPFA_FREQUENCY', p), 'embedding:BackendOptions');
    p.nStarts = 1;
    p.smoothWidthMs = 20;
    t.verifyError(@()embedding.fit(D, 'GPFA_FREQUENCY', p), 'embedding:Presmoothing');
    p.smoothWidthMs = 0;
    p.gpfaBackend.device = 'cuda';
    t.verifyError(@()embedding.fit(D, 'GPFA_FREQUENCY', p), 'embedding:BackendOptions');
end

function testFrequencyRecoveryAndReplay(t)
    [D, Z, p] = gpfaBackendFixture(12, 4, 50, 3);
    p.maxIterations = 80;
    p.unitIds = "unit"+(1:12);
    oldPath = path;
    before = rng;
    [m, r] = embedding.fit(D, 'GPFA_FREQUENCY', p);
    t.verifyEqual(path, oldPath);
    t.verifyEqual(rng, before);
    t.verifySize(r.latent{1}, [3 50]);
    t.verifyTrue(all(isfinite(cat(2, r.latent{:})), 'all'));
    t.verifyTrue(isreal(cat(2, r.latent{:})));
    qa = orth(cat(2, r.latent{:})');
    truth = cat(2, Z{:});
    qb = orth((truth-mean(truth, 2))');
    t.verifyGreaterThan(min(svd(qa'*qb)), .8);
    t.verifyEqual(m.backendInfo.trialLengths, repmat(50, 4, 1));
    t.verifyEqual(m.backendInfo.retainedUnitCount, 12);
    t.verifyTrue(m.backendInfo.approximate);
    t.verifyTrue(m.backendInfo.sourceVerified);
    t.verifyFalse(m.backendInfo.mexUsed);
    t.verifyNotEmpty(m.backendInfo.sourceLockSha256);
    t.verifyEqual(m.backendInfo.sourceRevision, performance.sourceRevision());
    t.verifyEqual(m.backendState.D, zeros(1, 3));
    t.verifyEqual(numel(m.backendState.yDims), 1);
    r2 = embedding.infer(m, D([4 1]), [], p.unitIds);
    t.verifyEqual(r2.latent, r.latent([4 1]), 'AbsTol', 1e-9);
    masked = true(12, 1); masked(1) = false;
    t.verifyEqual(size(embedding.infer(m, D, masked).latent{1}), [3 50]);
    t.verifyError(@()embedding.infer(m, D, [], flip(p.unitIds)), 'embedding:UnitOrder');
    file = [tempname '.mat'];
    cleanup = onCleanup(@()delete(file));
    save(file, 'm');
    saved = load(file);
    replay = embedding.infer(saved.m, D);
    t.verifyEqual(replay.latent, r.latent, 'AbsTol', 1e-9);
    [~, repeat] = embedding.fit(D, 'GPFA_FREQUENCY', p);
    t.verifyEqual(repeat.latent, r.latent, 'AbsTol', 1e-9);
end

function testFrequencyNeverCallsInvCholMex(t)
    % The reported mexUsed=false rests on the pinned call graph; a spy catches a changed snapshot.
    [D, ~, p] = gpfaBackendFixture(8, 3, 30, 2);
    p.maxIterations = 3;
    spyDir = tempname;
    mkdir(spyDir);
    cleanup = onCleanup(@()rmdir(spyDir, 's'));
    fid = fopen(fullfile(spyDir, 'invChol_mex.m'), 'w');
    fprintf(fid, 'function varargout = invChol_mex(varargin)\n    setappdata(0, ''neInvCholSpy'', true);\n');
    fprintf(fid, '    error(''spy:Called'', ''invChol_mex reached'');\nend\n');
    fclose(fid);
    addpath(spyDir, '-begin');
    if isappdata(0, 'neInvCholSpy')
        rmappdata(0, 'neInvCholSpy');
    end
    m = embedding.fit(D, 'GPFA_FREQUENCY', p);
    t.verifyFalse(isappdata(0, 'neInvCholSpy'));
    t.verifyFalse(m.backendInfo.mexUsed);
end

function testFrequencyFailureRestoresPath(t)
    [D, ~, p] = gpfaBackendFixture(8, 3, 30, 2);
    Y = D; Y{1}(1, 1) = NaN;
    oldPath = path;
    try
        embedding.internal.frequencyGPFA(Y, p);
    catch
    end
    t.verifyEqual(path, oldPath);
end

function testBayesianMetricCapabilities(t)
    [D, ~, p] = gpfaBackendFixture(8, 3, 30, 2);
    p.maxIterations = 3;
    m = embedding.fit(D, 'GPFA_FREQUENCY', p);
    a = metrics.modelAdapter(m);
    t.verifyTrue(a.capabilities.hasLoadings);
    t.verifyFalse(a.capabilities.hasLatentMarginalCovariance);
    t.verifyFalse(a.capabilities.canInferWithObservationMask);
    t.verifyFalse(a.capabilities.canEvaluatePredictiveDensity);
    t.verifyError(@()embedding.inferCausal(m, D), 'embedding:UnsupportedInference');
end

