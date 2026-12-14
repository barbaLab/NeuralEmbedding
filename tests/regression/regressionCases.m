function cases = regressionCases()
% REGRESSIONCASES Fixed-seed golden-output cases for the Part B regression suite.
%   cases = regressionCases() returns a struct array with fields
%     name     case name; the baseline file is baseline/<name>.mat
%     seeds    the seeds that fix the case's fixture and fits
%     compute  handle returning the case's outputs, already normalized
%
%   Outputs are normalized by removing every field or table variable named
%   in volatileFields() below, at any depth. Those fields record when, where
%   or with which source files a result was produced, not what was computed,
%   so they differ between runs or between commits of a pure refactor.
%
%   Fixtures are small on purpose: the whole suite must run in a few minutes
%   and the stored baseline must stay under 2 MB.
%
%   See also generateRegressionBaseline, testRegression.
    cases = [
        makeCase("countModels_PCA", struct('fixture', 1429, 'fit', 17), @()countModelCase("PCA"))
        makeCase("countModels_FA", struct('fixture', 1429, 'fit', 17), @()countModelCase("FA"))
        makeCase("countModels_GPFA", struct('fixture', 1429, 'fit', 17), @()countModelCase("GPFA"))
        makeCase("gpfaFrequency", struct('fixture', 1429, 'fit', 17), @gpfaFrequencyCase)
        makeCase("crossValidate", struct('fixture', 1429, 'cv', 5), @crossValidateCase)
        makeCase("crossValidateFlat_trialScore", struct('fixture', 1429, 'cv', 3), ...
            @()crossValidateFlatCase("trialScore", "default-v1"))
        makeCase("crossValidateFlat_prediction", struct('fixture', 1429, 'cv', 3), ...
            @()crossValidateFlatCase("prediction", "none"))
        makeCase("metricsRegistry", struct('embedding', 104, 'ensemble', 1001, 'dispatcher', 42), @metricsCase)
        makeCase("validateNE", struct('fixture', 20261105, 'cv', 31), @validateNECase)
        ];
end

function c = makeCase(name, seeds, compute)
    c = struct('name', name, 'seeds', seeds, 'compute', @()normalize(compute()));
end

function names = volatileFields()
% Fields that do not describe what was computed: every field written from a
% clock read (toc, datetime('now')) in the library code, plus those found by
% comparing two runs on one commit and a run after editing source files.
% Data hashes, model hashes, configuration and every computed value are still
% compared. Time grids such as TimeSeconds are data and are compared.
    timing = ["seconds", "Seconds", "fitSeconds", "evaluateSeconds", "iterationSeconds", ...
        "runtimeSeconds", "wallSeconds", "activeJobSeconds", "poolStartupSeconds"];
    timestamps = ["createdUTC", "created_utc", "updatedUTC", "attachedUTC", "fitTimeUTC", ...
        "startedUTC", "finishedUTC", "operationStartedUTC", "operationFinishedUTC", ...
        "StartUTC", "EndUTC"];
    host = "environment";  % RAM, peak memory, MEX paths, source manifest
    % Hashes, file lists and run IDs of the source code, which change with any edit.
    source = ["sourceRevision", "SourceRevision", "sourceHash", "SourceHash", "sourceManifestHash", ...
        "codeHash", "codeManifest", "engineFiles", "planHash", "jobPlanHash", "runId", "CacheKey"];
    % Hashes of records that contain timestamps; the hashed content is compared.
    derived = ["ConfigHash", "ArtifactHash"];
    names = [timing, timestamps, host, source, derived];
end

%% Cases

function out = countModelCase(method)
    [D, p] = countFixture();
    train = D(1:6);
    test = D(7:8);
    [model, result] = embedding.fit(train, method, p);
    out = struct('model', model, 'result', result);
    out.infer = embedding.infer(model, test, [], p.unitIds);
    out.inferCausal = embedding.inferCausal(model, test, p.unitIds);
    out.predictEach = embedding.predictUnits(model, test, "each");
    out.predictUnits = embedding.predictUnits(model, test, [3 8 12]);
    out.scoreTrials = embedding.scoreTrials(model, test);
    out.fitQuality = embedding.fitQuality(model, train);
end

function out = gpfaFrequencyCase()
    [D, p] = countFixture();
    train = D(1:6);
    test = D(7:8);
    [model, result] = embedding.fit(train, 'GPFA_FREQUENCY', p);
    out = struct('model', model, 'result', result);
    out.infer = embedding.infer(model, test, [], p.unitIds);
    out.predictUnits = embedding.predictUnits(model, test, [3 8 12]);
    out.scoreTrials = embedding.scoreTrials(model, test);
    out.fitQuality = embedding.fitQuality(model, train);
end

function out = crossValidateCase()
    [D, p] = countFixture();
    opts = struct('folds', 2, 'innerFolds', 2, 'seed', 5, 'foldMode', 'blocked', ...
        'fitOptions', rmfield(p, 'unitIds'), 'quality', struct('gate', false));
    out = embedding.crossValidate(D, ["PCA", "FA", "GPFA"], [1 2], opts);
end

function out = crossValidateFlatCase(score, qualityPolicy)
% The default quality policy flags every FA/GPFA fold of this fixture, so the
% trialScore case covers the quality gate and the refit schedule, and the
% prediction case, with policy "none", covers dimension selection.
    [D, p] = countFixture();
    opts = struct('design', "flat", 'score', score, 'folds', 3, 'seed', 3, 'trialIds', "t"+(1:8), ...
        'targets', .2, 'fitOptions', struct('transform', p.transform, 'tolerance', p.tolerance, ...
        'maxIterations', p.maxIterations), 'quality', struct('policy', qualityPolicy));
    out = embedding.crossValidate(D, ["PCA", "GPFA_FREQUENCY"], [2 3], opts);
end

function out = metricsCase()
    in = embeddingMetricInput();
    names = string({metrics.registry().name});
    for name = names
        switch name
            case "cvPrediction"
                r = metrics.evaluate(in, name, 'Method', 'FA', 'DimensionGrid', [1, 2], ...
                    'InnerFolds', 2, 'FitOptions', struct('tolerance', 1e-3));
            case "subspaceAlignment"
                r = metrics.evaluate(in, name, 'Comparison', in);
            case "flowPredictability"
                r = metrics.evaluate(in, name, 'HorizonsSeconds', [0.02, 0.04], 'InnerFolds', 2);
            case "taskPhaseDecoding"
                r = metrics.evaluate(in, name, 'ClassNames', ["early", "late"], 'InnerFolds', 2);
            case "eventConvergence"
                r = metrics.evaluate(in, name, 'PreWindow', [-0.2, -0.1], 'EventWindow', [0, 0.1]);
            case "taskReliability"
                [ensemble, registry] = ensembleMetricInput();
                r = metrics.evaluate(ensemble, name, struct('SplitRegistry', registry, 'Seed', 42));
            otherwise
                r = metrics.evaluate(in, name);
        end
        out.(name) = r;
    end
end

function out = validateNECase()
    NE = neSessions();
    cfg = execution.config(struct('methods', "PCA", 'dimensions', [1 2], ...
        'areas', "A", 'outerFolds', 3, 'innerFolds', 2, 'foldMode', 'random', ...
        'fitFinal', true, 'diagnostics', false, 'seed', 31));
    folder = tempname;
    cleanup = onCleanup(@()removeFolder(folder));  %#ok<NASGU>
    out = validateNE(NE, cfg, folder);
end

%% Fixtures

function [D, p] = countFixture()
% High-SNR smooth-latent counts (tests/fixtures/gpfaBackendFixture, seed 1429).
    % At the fixture's tolerance (1e-4) every method converges well within
    % 200 iterations (frequency GPFA needs 69), so fits are accepted and the
    % cases exercise the numerical path, not only the failure records.
    [D, ~, p] = gpfaBackendFixture(14, 8, 40, 3);
    p.maxIterations = 200;
    p.unitIds = "unit"+(1:14);
end

function in = embeddingMetricInput()
% The examples/metrics_synthetic.m data set and FA embedding.
    s = RandStream('Threefry', 'Seed', 104);
    time = (-12:11)'*0.02;
    counts = cell(12, 1);
    for j = 1:12
        probability = 0.15+(1:6)'*0.035*(1+sin((0:23)*0.25+j*0.03));
        counts{j} = zeros(6, 24);
        for repeat = 1:12
            counts{j} = counts{j}+(rand(s, 6, 24) < probability);
        end
    end
    meta = struct('AnimalID', 'syntheticAnimal', 'SessionID', 'syntheticSession', ...
        'Phase', 'Pre', 'Area', 'synthetic', 'ConditionID', 'task', ...
        'TrialID', 'trial'+string((1:12)'), 'unitMatchingValidated', true, ...
        'TrialPopulation', 'synthetic; no recorded observations');
    [model, z] = embedding.fit(counts, 'FA', struct('dimension', 2, 'tolerance', 1e-3));
    in = metrics.fromEmbedding(model, z, counts, time, meta);
    for j = 1:12
        in.trials(j).TaskEpoch = repelem(["early"; "late"], 12);
    end
end

function [in, registry] = ensembleMetricInput()
% Two-area audited ensemble (the tests/testNeuralDynamics fixture, 30 trials).
    n = 30;
    ids = "trial"+compose('%03d', (1:n)');
    outcome = repmat("Success", n, 1);
    outcome(1:3) = "Failure";
    T = table(repmat("rat", n, 1), repmat("session", n, 1), repmat("Pre", n, 1), ids, ids, ...
        outcome, true(n, 1), (1:n)', 'VariableNames', {'animal_id', 'session_id', 'phase', ...
        'original_trial_id', 'trial_group_id', 'trial_outcome', 'selected_for_neural', 'source_index'});
    T.rfa_source_trial_key = "R"+ids;
    T.s1_source_trial_key = "S"+ids;
    for f = ["identity", "overlap", "sync", "chronology"]
        T.(f+"_verified") = repmat("true", n, 1);
        T.(f+"_evidence") = repmat("synthetic known source", n, 1);
    end
    T.acquisition_index = (1:n)';
    T.grasp_time = (1:n)'*10;
    edges = -.2:.02:.2;
    time = (edges(1:end-1)+edges(2:end))/2;
    T.bin_edges = repmat({edges}, n, 1);
    T.alignment_event = repmat("GraspStarted", n, 1);
    T = datareader.trialManifest(T);
    stream = RandStream('mt19937ar', 'Seed', 1001);
    areas = ["RFA", "S1"];
    nUnits = [4 3];
    keys = [T.rfa_source_trial_key, T.s1_source_trial_key];
    payload = cell(2, 1);
    for a = 1:2
        nu = nUnits(a);
        U = table(repmat("rat", nu, 1), repmat("session", nu, 1), "unit"+string((1:nu)'), ...
            repmat(areas(a), nu, 1), (1:nu)', ...
            'VariableNames', {'animal_id', 'session_id', 'unit_id', 'area', 'source_row'});
        D = arrayfun(@(~)randi(stream, 5, nu, numel(time))-1, (1:n)', 'UniformOutput', false);
        payload{a} = struct('counts', {D}, 'trialKeys', keys(:, a), 'time', time, 'binEdges', edges, ...
            'alignmentEvent', "GraspStarted", 'graspTimes', T.grasp_time, ...
            'unitManifest', datareader.unitManifest(U));
    end
    views = datareader.ensembleViews(payload, T);
    in = metrics.fromEnsemble(views{end});
    registry = embedding.splitRegistry(T);
end

function NE = neSessions()
% Two synthetic sessions (the tests/testNEPipeline fixture).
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
end

function removeFolder(folder)
    if isfolder(folder)
        rmdir(folder, 's');
    end
end

%% Normalization

function x = normalize(x)
% Remove volatile fields at any depth of structs, cells and tables. The stack
% text of a stored exception (identifier, message, report) names call sites
% and line numbers; its identifier and message are kept. An execution.record
% loses its id, parents and source: the id hashes the source revision, and
% the parents are ids. Its kind, inputs, options, seed and payload are kept.
    drop = volatileFields();
    if isstruct(x)
        x = rmfield(x, intersect(fieldnames(x), drop));
        if all(isfield(x, {'schemaVersion', 'kind', 'optionsHash', 'payload'}))
            x = rmfield(x, intersect(fieldnames(x), {'id', 'parents', 'source'}));
        end
        if all(isfield(x, {'identifier', 'message', 'report'}))
            x = rmfield(x, 'report');
        end
        for f = string(fieldnames(x))'
            for k = 1:numel(x)
                x(k).(f) = normalize(x(k).(f));
            end
        end
    elseif iscell(x)
        x = cellfun(@normalize, x, 'UniformOutput', false);
    elseif istable(x)
        x = removevars(x, intersect(x.Properties.VariableNames, drop));
        for v = string(x.Properties.VariableNames)
            if iscell(x.(v)) || isstruct(x.(v)) || istable(x.(v))
                x.(v) = normalize(x.(v));
            end
        end
    end
end
