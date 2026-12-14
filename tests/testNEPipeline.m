function tests = testNEPipeline
% testNEPipeline Check extraction, generic dispatch, source identity and attachment.
    tests = functiontests(localfunctions);
end

function [NE, cfg] = fixture()
    stream = RandStream('mt19937ar', 'Seed', 20261105);
    D = cell(12, 1);
    for ii = 1:numel(D)
        D{ii} = randi(stream, [0 5], 6, 24);
    end
    data = datareader.read(D, struct('fs', 50, 'animal', "animal", ...
        'session', "session-one", 'area', repelem(["A"; "B"], 3), ...
        'condition', repmat(["Success"; "Failure"], 6, 1), ...
        'unitIds', "unit"+string((1:6)'), 'trialIds', "trial"+string((1:12)'), ...
        'groupIds', repelem("group"+string((1:6)'), 2)));
    a = NeuralEmbedding(data, 'fitOptions', struct('dimension', 1));
    data.session = "session-two";
    b = NeuralEmbedding(data, 'fitOptions', struct('dimension', 1));
    NE = [a; b];
    cfg = execution.config(struct('methods', "PCA", 'dimensions', [1 2], ...
        'areas', "A", 'outerFolds', 3, 'innerFolds', 2, 'foldMode', 'random', ...
        'fitFinal', false, 'diagnostics', false, 'seed', 31));
end

function testExtractIgnoresDisplayAndRetainsSource(t)
    [NE, ~] = fixture();
    ne = NE(1);
    ne.aMask = "B";
    ne.cMask = "Failure";
    ne.findEmbedding('PCA');
    model = ne.Model;
    E = ne.E;
    before = rng;
    sessions = extract.fromNE(reshape(NE, 1, []), struct('binWidthMs', 40));
    t.verifyEqual(rng, before);
    t.verifyEqual(ne.Model, model);
    t.verifyEqual(ne.E, E);
    t.verifyEqual(ne.ModelAreas, "B");
    t.verifyEqual(nnz(ne.cMask), 6);
    t.verifyEqual(numel(sessions), 2);
    t.verifyEqual(numel(sessions(1).counts), 12);
    t.verifySize(sessions(1).counts{1}, [6 12]);
    t.verifyEqual(sessions(1).counts{1}, ne.D{1}(:, 1:2:end)+ne.D{1}(:, 2:2:end));
    t.verifyEqual(sessions(1).trialIds, ne.TrialIds);
    t.verifyEqual(sessions(1).groupIds, ne.GroupIds);
    t.verifyEqual(sessions(1).phase, "unspecified");
    t.verifyEqual(sessions(1).provenance.sourceIndex, 1);
    t.verifyEqual(extract.fromNE({NE(1), NE(2)}), extract.fromNE(NE));
    execution.internal.assertValues(sessions);
    t.verifyError(@()execution.internal.assertValues(struct('handle', ne)), 'execution:WorkerValue');
end

function testUnequalGridsAndExplicitWindows(t)
    [NE, ~] = fixture();
    counts = NE(1).D;
    counts{end} = counts{end}(:, 1:21);
    ne = NeuralEmbedding(counts, 'fs', 50, 'animal', "unequal", 'session', "one");
    s = extract.fromNE(ne, struct('binWidthMs', 40));
    t.verifyEqual(size(s.counts{end}, 2), 10);
    t.verifyEqual(s.provenance.discardedTrailingSamples(end), 1);
    t.verifyEqual(numel(s.time{end}), 10);
    t.verifyError(@()extract.fromNE(ne, struct('binWidthMs', 30)), 'extract:BinWidth');
    t.verifyError(@()extract.fromNE(ne, struct('binWidthMs', 40, 'window', [0 .42])), 'extract:Window');
    t.verifyError(@()extract.fromNE(ne, struct('window', [0 2])), 'extract:Window');
    t.verifyFalse(s.provenance.reader.trialIdsProvided);
    centered = NeuralEmbedding(NE(1).D, 'time', .01+(0:23)*.02, ...
        'animal', "centered", 'session', "one");
    fullWindow = extract.fromNE(centered, struct('binWidthMs', 20, 'window', [0 .48]));
    t.verifyEqual(fullWindow.counts, centered.D);
end

function testSerialParityResumeAndNoMutation(t)
    [NE, cfg] = fixture();
    folder = tempname;
    cleanup = onCleanup(@()removeRun(folder)); %#ok<NASGU>
    before = rng;
    run = validateNE(NE, cfg, folder);
    t.verifyEqual(run.execution.status, 'complete');
    t.verifyEqual(rng, before);
    t.verifyEmpty(NE(1).ValidationResults);
    t.verifyEmpty(NE(1).Model{1});
    s = extract.fromNE(NE(1), struct('binWidthMs', cfg.binWidthMs));
    units = s.area == "A";
    D = cellfun(@(x)x(units, :), s.counts, 'UniformOutput', false);
    p = cfg.fitOptions;
    p.unitIds = s.unitIds(units);
    cv = embedding.crossValidate(D, cfg.methods, cfg.dimensions, ...
        struct('seed', cfg.seed+1, 'folds', 3, 'innerFolds', 2, ...
        'foldMode', cfg.foldMode, 'groupIds', s.groupIds, 'fitOptions', p, ...
        'quality', struct('gate', false, 'refit', struct('maxAttempts', 1)))); % as countModels
    t.verifyEqual(payloadOf(run, "cv").summary, cv.summary);
    t.verifyEqual(payloadOf(run, "cv").outerFoldId, cv.outerFoldId);
    cfg.execution.Resume = true;
    resumed = validateNE(NE, cfg, folder);
    t.verifyEqual(resumed.results, run.results);
    t.verifyTrue(all(resumed.execution.manifest.reusedJobs));
    cfg.dimensions = 1;
    t.verifyError(@()validateNE(NE, cfg, folder), 'execution:ResumeMismatch');
end

function testAttachmentIsExplicitTransactionalAndIdempotent(t)
    [NE, cfg] = fixture();
    folder = tempname;
    cleanup = onCleanup(@()removeRun(folder)); %#ok<NASGU>
    run = validateNE(NE, cfg, folder);
    original = NE(2).TrialIds;
    NE(2).TrialIds = flip(original);
    t.verifyError(@()attachRun(NE, run), 'NeuralEmbedding:TrialIdentity');
    t.verifyEmpty(NE(1).ValidationResults);
    NE(2).TrialIds = original;
    [~, attached] = attachRun(NE, run);
    t.verifyTrue(all(attached.status == "attached"));
    t.verifyEqual(numel(NE(1).ValidationResults), 1);
    ids = string(cellfun(@(r)r.id, run.results{1}, 'UniformOutput', false));
    t.verifyEqual(NE(1).Results.id, ids);
    t.verifyEqual(NE(1).Results.status, repmat("current", numel(ids), 1));
    t.verifyEqual(NE(1).Results.origin, repmat("run:"+string(run.execution.manifest.runId), numel(ids), 1));
    attachRun(NE, run);
    t.verifyEqual(numel(NE(1).ValidationResults), 1);
    t.verifyEqual(NE(1).Results.id, ids);
    NE(2).UnitIds(1) = "renamed";  % a unit of area A: its records go stale
    t.verifyEqual(NE(2).Results.status, repmat("stale", height(NE(2).Results), 1));
    NE(2).UnitIds(1) = "unit1";
    report = reporting.summarizeEmbeddingValidation(NE);
    t.verifyEqual(height(report.outerFolds), height(run.validation));
    filename = [tempname '.mat'];
    matCleanup = onCleanup(@()delete(filename)); %#ok<NASGU>
    save(filename, 'NE', '-v7.3');
    restored = load(filename, 'NE');
    t.verifyEqual(restored.NE(1).ValidationResults, NE(1).ValidationResults);
end

function testSubsetCannotAttachToFullObjects(t)
    [NE, cfg] = fixture();
    cfg.maxTrials = 6;
    folder = tempname;
    cleanup = onCleanup(@()removeRun(folder)); %#ok<NASGU>
    run = validateNE(NE, cfg, folder);
    t.verifyEqual(numel(run.selectionAudit(1).selectedTrialIds), 6);
    t.verifyError(@()attachRun(NE, run), 'NeuralEmbedding:TrialIdentity');
    t.verifyEmpty(NE(1).ValidationResults);
end

function testModelHashAndFrozenReconstruction(t)
    [NE, cfg] = fixture();
    cfg.fitFinal = true;
    folder = tempname;
    cleanup = onCleanup(@()removeRun(folder)); %#ok<NASGU>
    run = validateNE(NE(1), cfg, folder);
    original = load(fullfile(folder, 'inputs.mat'), 'sessions');
    fit = payloadOf(run, "model");
    ne = NeuralEmbedding.fromSessionFit(original.sessions, fit, 'Area', "A");
    t.verifyEqual(ne.Model{1}, fit.model);
    t.verifyEqual(ne.E, fit.inference.latent, 'AbsTol', 1e-10);
    altered = original.sessions;
    altered.counts{1}(1, 1) = altered.counts{1}(1, 1)+1;
    t.verifyError(@()NeuralEmbedding.fromSessionFit(altered, fit, 'Area', "A"), ...
        'NeuralEmbedding:Population');
    attachRun(ne, run);
    t.verifyEqual(numel(ne.ValidationResults), 1);
end

function testSplitPolicyAndVerifiedGate(t)
    [NE, cfg] = fixture();
    cfg.foldMode = "";
    folder = tempname;
    t.verifyError(@()validateNE(NE, cfg, folder), 'execution:SplitPolicy');
    t.verifyFalse(isfolder(folder));
    cfg.foldMode = 'random';
    cfg.provenancePolicy = 'verified';
    t.verifyError(@()validateNE(NE, cfg, folder), 'execution:Provenance');
    cfg.provenancePolicy = 'provisional';
    cfg.splits = struct('animal', "animal", 'session', "session-one", ...
        'outerFoldId', repmat((1:3)', 4, 1));
    t.verifyError(@()validateNE(NE(1), cfg, folder), 'execution:Splits');
end

function testMatchingAndConditionsAreExplicitAndAudited(t)
    [NE, cfg] = fixture();
    sessions = extract.fromNE(NE);
    sessions(2).unitIds(3) = "unmatched";
    sessions(2).conditions(11) = "Failure";
    cfg.matchUnits = true;
    cfg.matchTrialCounts = true;
    cfg.conditions = "Success";
    [selected, audit] = execution.selectSessions(sessions, cfg);
    t.verifyEqual(selected(1).unitIds, sessions(1).unitIds([1 2 4 5 6]));
    t.verifyEqual(selected(2).unitIds, selected(1).unitIds);
    t.verifyEqual(cellfun(@numel, {selected.counts}), [5 5]);
    t.verifyTrue(all(selected(1).conditions == "Success"));
    t.verifyEqual(audit(1).originalTrialIds, sessions(1).trialIds);
    t.verifyEqual(audit(1).selectedTrialIds, selected(1).trialIds);
    sessions(2).area(1) = "B";
    t.verifyError(@()execution.selectSessions(sessions, cfg), 'execution:UnitArea');
end

function testBackendAcceptsAnotherProjectionAndItsOptions(t)
    [NE, cfg] = fixture();
    fixtureDir = fullfile(fileparts(mfilename('fullpath')), 'fixtures');
    addpath(fixtureDir);
    pathCleanup = onCleanup(@()rmpath(fixtureDir)); %#ok<NASGU>
    cfg.engine = "neTestEngine";
    cfg.methods = "FixtureProjection";
    cfg.fitOptions = struct('fixtureValue', 42);
    cfg.engineOptions = struct('fixtureValue', 7);
    folder = tempname;
    cleanup = onCleanup(@()removeRun(folder)); %#ok<NASGU>
    run = validateNE(NE, cfg, folder);
    t.verifyEqual(run.execution.status, 'complete');
    t.verifyTrue(all(run.validation.method == "FixtureProjection"));
    t.verifyTrue(all(run.validation.r2Event == -1));
    report = reporting.summarizeEmbeddingValidation(run);
    t.verifyTrue(all(report.outerFolds.method == "FixtureProjection"));
    t.verifyEqual(report.outerFolds.r2Event, run.validation.r2Event);
end

function testRegistryMapsByIdentityAndRejectsSampledPopulation(t)
    [NE, cfg] = fixture();
    ne = NE(1);
    n = ne.nTrial;
    T = table(repmat(string(ne.Animal), n, 1), repmat(string(ne.Session), n, 1), ...
        repmat("Pre", n, 1), ne.TrialIds, ne.GroupIds, ne.Conditions, true(n, 1), (1:n)', ...
        'VariableNames', {'animal_id', 'session_id', 'phase', 'original_trial_id', ...
        'trial_group_id', 'trial_outcome', 'selected_for_neural', 'source_index'});
    for field = ["identity", "overlap"]
        T.(field+"_verified") = repmat("true", n, 1);
        T.(field+"_evidence") = repmat("Known synthetic trial/group generation", n, 1);
    end
    registry = embedding.splitRegistry(T, struct('OuterFolds', 3, 'InnerFolds', 2));
    t.verifyEqual(registry.status, "validated");
    cfg.foldMode = "";
    cfg.provenancePolicy = 'verified';
    cfg.splits = struct('animal', string(ne.Animal), 'session', string(ne.Session), ...
        'trialIds', flip(ne.TrialIds), 'trialKeys', flip(ne.TrialIds), 'splitRegistry', registry);
    folder = tempname;
    cleanup = onCleanup(@()removeRun(folder)); %#ok<NASGU>
    run = validateNE(ne, cfg, folder);
    t.verifyEqual(run.execution.status, 'complete');
    expected = embedding.internal.registryFolds(registry, ne.TrialIds);
    t.verifyEqual(payloadOf(run, "cv").outerFoldId, expected);
    t.verifyEqual(payloadOf(run, "cv").provenanceStatus, "validated");
    attachRun(ne, run);
    t.verifyEqual(numel(ne.ValidationResults), 1);
    cfg.maxTrials = 6;
    other = tempname;
    t.verifyError(@()validateNE(ne, cfg, other), 'embedding:RegistryKeys');
    t.verifyFalse(isfolder(other));
end

function testScalarFacadeSharesEngineAndSeed(t)
    [NE, cfg] = fixture();
    ne = NE(1);
    ne.aMask = "A";
    options = struct('foldMode', 'random', 'seed', 17, 'folds', 3, 'innerFolds', 2);
    cv = ne.validateEmbedding("PCA", cfg.dimensions, options);
    counts = ne.P;
    p = embedding.options();
    p.unitIds = ne.UnitIds(ne.Area == "A");
    p.minActiveTrialFraction = ne.acceptanceRatio;
    expected = embedding.crossValidate(counts, "PCA", cfg.dimensions, ...
        struct('foldMode', 'random', 'seed', 17, 'folds', 3, 'innerFolds', 2, ...
        'groupIds', ne.GroupIds, 'fitOptions', p, ...
        'quality', struct('gate', false, 'refit', struct('maxAttempts', 1))));
    t.verifyEqual(cv.summary, expected.summary);
    t.verifyEqual(cv.options.seed, 17);
    t.verifyEmpty(ne.Model{1});
end

function testExternalEngineSourceIsHashed(t)
    [~, cfg] = fixture();
    folder = tempname;
    mkdir(folder);
    fixtureFile = fullfile(fileparts(mfilename('fullpath')), 'fixtures', 'neTestEngine.m');
    external = fullfile(folder, 'neExternalTestEngine.m');
    code = strrep(fileread(fixtureFile), 'neTestEngine', 'neExternalTestEngine');
    fid = fopen(external, 'w');
    assert(fid >= 0);
    fprintf(fid, '%s', code);
    fclose(fid);
    addpath(folder);
    cleanup = onCleanup(@()removeEngine(folder)); %#ok<NASGU>
    cfg.engine = "neExternalTestEngine";
    source = execution.source(cfg);
    isExternal = startsWith(source.path, "external:");
    t.verifyEqual(nnz(isExternal), 1);
    t.verifyEqual(source.sha256(isExternal), performance.fileHash(external));
    fid = fopen(external, 'a');
    assert(fid >= 0);
    fprintf(fid, '\n%% External source mutation for the resume identity check.\n');
    fclose(fid);
    t.verifyNotEqual(performance.hash(execution.source(cfg)), performance.hash(source));
end

function testObjectArraySerialAndProcessParity(t)
    t.assumeTrue(logical(license('test', 'Distrib_Computing_Toolbox')));
    [NE, cfg] = fixture();
    a = tempname;
    b = tempname;
    cleanup = onCleanup(@()removeRuns(a, b)); %#ok<NASGU>
    pool = gcp('nocreate');
    owned = isempty(pool);
    if owned
        pool = parpool('Processes', 2);
    end
    poolCleanup = onCleanup(@()closePool(pool, owned)); %#ok<NASGU>
    serial = validateNE(NE, cfg, a);
    cfg.execution.ExecutionMode = 'cohort';
    cfg.execution.MaxWorkers = pool.NumWorkers;
    cfg.execution.MaxInFlight = min(2, pool.NumWorkers);
    cfg.execution.AvailableRAMBytes = 8*1024^3;
    parallel = validateNE(NE, cfg, b);
    t.verifyEqual(parallel.validation, serial.validation);
    t.verifyTrue(performance.compareResults(parallel.results, serial.results).passed);
end

function closePool(pool, owned)
    if owned && isvalid(pool)
        delete(pool);
    end
end

function removeRuns(a, b)
    removeRun(a);
    removeRun(b);
end

function removeEngine(folder)
    rmpath(folder);
    removeRun(folder);
end

function payload = payloadOf(run, kind)
% The payload of the one record of this kind in the run's first job.
    records = run.results{1};
    kinds = string(cellfun(@(r)r.kind, records, 'UniformOutput', false));
    payload = records{kinds == kind}.payload;
end

function removeRun(folder)
    assert(strcmp(fileparts(folder), strip(tempdir, 'right', filesep)));
    if isfolder(folder)
        rmdir(folder, 's');
    end
end
