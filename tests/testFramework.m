function tests = testFramework
    tests = functiontests(localfunctions);
end
function D = fixture()
    s = RandStream('mt19937ar', 'Seed', 822);
    D = arrayfun(@(~)randi(s, 5, 5, 20)-1, (1:12)', 'UniformOutput', false);
end
function testReaderEquivalentFormats(t)
    D = fixture();
    p = struct('fs', 50, 'area', repmat("RFA", 5, 1), ...
        'condition', repmat("task", 12, 1), 'unitIds', "unit"+string((1:5)'));
    a = datareader.read(D, p);
    b = datareader.read(cat(3, D{:}), p);
    s = repmat(struct(), 12, 1);
    for j = 1:12
        s(j).counts = D{j};
        s(j).time = a.time{j};
        s(j).area = p.area;
        s(j).condition = "task";
        s(j).unitIds = p.unitIds;
    end
    c = datareader.read(s);
    t.verifyEqual(a.counts, b.counts);
    t.verifyEqual(a.time, b.time);
    t.verifyEqual(a.counts, c.counts);
    t.verifyEqual(a.time, c.time, 'AbsTol', 1e-12);
    t.verifyEqual(a.unitIds, c.unitIds);
    t.verifyEqual(c.fs, 50, 'AbsTol', 1e-10);
    t.verifyEqual(a.time{1}(1), 0);
    t.verifyFalse(a.provenance.groupIdsProvided);
    again = datareader.read(a);
    t.verifyEqual(again.counts, a.counts);
    t.verifyEqual(again.trialIds, a.trialIds);
    single = datareader.read(struct('data', D{1}));
    t.verifyEqual(single.counts, D(1));
    t.verifyEqual(single.fs, 1000);
end
function testReaderUnequalTrialsAndOrder(t)
    D = fixture();
    D{2} = D{2}(:, 1:13);
    ids = ["z";"a";"b";"e";"d"];
    time = cellfun(@(x)(0:size(x, 2)-1)*.01-.1, D, 'UniformOutput', false);
    a = datareader.read(D, struct('time', {time}, 'unitIds', ids, 'trialIds', flip("T"+string((1:12)'))));
    t.verifyFalse(a.homogeneous);
    t.verifyEqual(a.unitIds, ids);
    t.verifySize(a.counts{2}, [5 13]);
    t.verifyEqual(a.trialIds(1), "T12");
    t.verifyEqual(a.fs, 100, 'AbsTol', 1e-10);
    b = struct('data', D(1:2), 'unitIds', {ids;flip(ids)});
    t.verifyError(@()datareader.read(b), 'datareader:Metadata');
end
function testReaderRejectsInvalidCountsAndShapes(t)
    t.verifyError(@()datareader.read(ones(2, 4)*.5), 'datareader:Counts');
    t.verifyError(@()datareader.read(-ones(2, 4)), 'datareader:Counts');
    t.verifyError(@()datareader.read(ones(2, 4, 2, 2)), 'datareader:Dimensions');
    t.verifyError(@()datareader.read(repmat({ones(2, 4)}, 2, 2)), 'datareader:Trials');
    t.verifyError(@()datareader.read({ones(2, 4);ones(3, 4)}), 'datareader:TrialSize');
    t.verifyError(@()datareader.read(struct('counts', ones(2, 4), 'data', ones(2, 4))), 'datareader:Input');
    t.verifyError(@()datareader.read(struct('data', ones(2, 4), 'Time', 0:3)), 'datareader:InputFields');
    a = datareader.read(sparse(logical(eye(3))));
    t.verifyEqual(a.counts{1}, eye(3));
end
function testReaderRejectsMetadataConflicts(t)
    D = fixture();
    p = struct('time', (0:19)*.02, 'fs', 100);
    t.verifyError(@()datareader.read(D, p), 'datareader:Time');
    p = struct('time', [0 .02 .04 .06 .07:.02:.37]);
    t.verifyError(@()datareader.read(D, p), 'datareader:Time');
    t.verifyError(@()datareader.read(D, struct('unitIds', ones(5, 1))), 'datareader:IDs');
    t.verifyError(@()datareader.read(D, struct('condition', repmat("", 12, 1))), 'datareader:Metadata');
    t.verifyError(@()datareader.read(D, struct('trialIds', repmat("T", 12, 1))), 'datareader:IDs');
    s = struct('counts', {D}, 'area', repmat("RFA", 5, 1));
    t.verifyError(@()datareader.read(s, struct('area', repmat("S1", 5, 1))), 'datareader:Conflict');
end
function testObjectUsesCanonicalOptionsAndIdentity(t)
    D = fixture();
    ids = "trial"+string((12:-1:1)');
    groups = repelem(["a";"b";"c";"d";"e";"f"], 2);
    p = struct('dimension', 2, 'binWidthMs', 40, 'transform', 'none', 'standardize', true, 'smoothWidthMs', 0);
    ne = NeuralEmbedding(D, 'fs', 50, 'trialIds', ids, 'groupIds', groups, 'fitOptions', p);
    ne.findEmbedding('PCA');
    counts = cellfun(@(x)x(:, 1:2:end)+x(:, 2:2:end), D, 'UniformOutput', false);
    [model, inferred] = embedding.fit(counts, 'PCA', p);
    t.verifyEqual(ne.E, inferred.latent, 'AbsTol', 1e-10);
    t.verifyEqual(ne.Model{1}.options, model.options);
    t.verifyEqual(ne.Model{1}.trainingTrialIDs, ids);
    t.verifyEqual(ne.TrialIds, ids);
    ne.Meta.MetricMetadata = struct('AnimalID', "A", 'SessionID', "S", 'Phase', "Pre");
    in = ne.metricInput();
    t.verifyEqual(string({in.trials.TrialID})', ids);
    t.verifyEqual(string({in.trials.GroupID})', groups);
    ne.FitOptions.dimension = 4;
    t.verifyError(@()ne.findEmbedding('PCA'), 'embedding:ObjectOptions');
end
function testObjectSharesReaderAndRejectsRetiredMethods(t)
    D = fixture();
    a = NeuralEmbedding(D, 'fs', 50, 'fitOptions', struct('dimension', 2));
    b = NeuralEmbedding(cat(3, D{:}), 'fs', 50, 'fitOptions', struct('dimension', 2));
    t.verifyEqual(a.D, b.D);
    t.verifyEqual(a.RawTime, b.RawTime);
    t.verifyEqual(a.P, b.P);
    c = NeuralEmbedding(D, 'time', (-.19:.02:.19), 'fitOptions', struct('binWidthMs', 20));
    t.verifyEqual(c.BinWidth, 20, 'AbsTol', 1e-10);
    t.verifyError(@()a.findEmbedding('MCCA'), 'embedding:UnsupportedMethod');
    t.verifyError(@()a.findEmbedding('unknown'), 'embedding:UnsupportedMethod');
    t.verifyError(@()a.computeMetrics('DPrime'), 'metrics:Deprecated');
end
function testStrictOptionFactories(t)
    t.verifyError(@()embedding.options(struct('standardize', [true false])), 'embedding:Options');
    t.verifyError(@()embedding.options(struct('typo', 1), "cv"), 'embedding:CVOptions');
    t.verifyError(@()datareader.options(struct('binwidth', 20)), 'datareader:Options');
    t.verifyError(@()diagnostics.options('parallelAnalysis', struct('useParallel', "yes")), 'diagnostics:Options');
    t.verifyError(@()diagnostics.options('participationRatio', struct('unknown', 1)), 'diagnostics:Options');
    p = embedding.options(struct(), "cv");
    t.verifyEqual(p.innerFolds, 3);
    t.verifyEqual(p.fitOptions, embedding.options());
    t.verifyFalse(isfield(embedding.options(), 'cv'));  % fitted models store fit options only
end
function testSelectionDefaultAndNumericParity(t)
    D = fixture();
    flat = struct('design', "flat");
    a = embedding.crossValidate(D, 'PCA', [1 2], flat);
    b = embedding.crossValidate(cat(3, D{:}), 'PCA', [1 2], embedding.options(flat, "cv"));
    t.verifyEqual(a.summary.score, b.summary.score, 'AbsTol', 1e-12);
    t.verifyTrue(isfinite(a.selectedDimension));
    t.verifyEqual(a.outerFoldId, b.outerFoldId);
    t.verifyError(@()embedding.crossValidate(D, 'PCA', [1 2], struct('typo', 1)), 'embedding:CVOptions');
end
function testDiagnosticOrientationAndSharedPR(t)
    D = fixture();
    X = sqrt(D{1});
    a = diagnostics.ParticipationRatio(X);
    b = diagnostics.ParticipationRatio({X});
    t.verifyEqual(a, b, 'AbsTol', 1e-12);
    C = cov(X', 1);
    t.verifyEqual(a, diagnostics.ParticipationRatio(C, struct('input', 'covariance')), 'AbsTol', 1e-12);
    p = struct('nShuffle', 9, 'seed', 24);
    a = diagnostics.ParallelAnalysis(X, p);
    b = diagnostics.ParallelAnalysis({X}, p);
    t.verifyEqual(a.obs_eig, b.obs_eig);
    t.verifyEqual(a.null_eig, b.null_eig);
    t.verifyEqual(numel(a.obs_eig), size(X, 1));
end
function testArchiveExcludedFromRuntime(t)
    t.verifyEmpty(which('embedding.PCA.loadParams'));
    t.verifyEmpty(which('datareader.convert.Cell'));
    t.verifyEmpty(which('embedding.MCCA'));
    t.verifyEmpty(which('metrics.Arclength'));
    manifest = performance.sourceManifest();
    t.verifyFalse(any(startsWith(manifest.path, "deprecated")));
    t.verifyTrue(any(contains(manifest.path, "datareader")));
end
