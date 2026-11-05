function tests = testWorkflowIntegration
% TESTWORKFLOWINTEGRATION Verify frozen-fit bridge, CV lifecycle and reports.
    tests = functiontests(localfunctions);
end

function session = fixture()
    stream = RandStream('mt19937ar', 'Seed', 20261029);
    D = cell(12, 1);
    for kk = 1:12
        D{kk} = randi(stream, [0, 5], 6, 24);
    end
    session = datareader.read(D, struct('fs', 50, ...
        'area', [repmat("RFA", 4, 1); repmat("S1", 2, 1)], ...
        'unitIds', "u" + string((1:6)'), ...
        'trialIds', "trial" + string((1:12)'), ...
        'groupIds', repelem("group" + string((1:6)'), 2), ...
        'condition', repelem(["Success"; "Failure"], 6), ...
        'animal', "A16", 'session', "T5"));
end

function [model, counts] = fittedArea(s, d)
    if nargin < 2
        d = 3;
    end
    keep = s.area == "RFA";
    counts = cellfun(@(x)x(keep, :), s.counts, 'UniformOutput', false);
    model = embedding.fit(counts, 'PCA', struct('dimension', d, ...
        'binWidthMs', 20, 'unitIds', s.unitIds(keep)));
    model.trainingTrialIDs = s.trialIds;
end

function testAttachNoRefitAndParity(t)
    s = fixture();
    [model, counts] = fittedArea(s);
    ne = NeuralEmbedding(s, 'fitOptions', struct('dimension', 3, 'binWidthMs', 20));
    ne.aMask = "RFA";
    state = rng;
    p = ne.attachModel("RFA", model, 'SourceID', "fixture-01");
    t.verifyEqual(rng, state);
    t.verifyEqual(ne.Model{1}, model);
    expected = embedding.infer(model, counts, [], s.unitIds(s.area == "RFA"));
    t.verifyEqual(ne.E, expected.latent, 'AbsTol', 1e-10);
    t.verifyEqual(p.sourceID, "fixture-01");
    t.verifyEqual(p.role, "fullData");
    t.verifyEqual(ne.ModelProvenance{1}.method, "PCA");
end

function testRejectedImportsRemainTransactional(t)
    s = fixture();
    [model, ~] = fittedArea(s);
    ne = NeuralEmbedding(s, 'fitOptions', struct('dimension', 3));
    ne.aMask = "RFA";
    ne.attachModel("RFA", model);
    previous = ne.Model{1};
    bad = model;
    bad.inputUnitIds = flip(bad.inputUnitIds);
    t.verifyError(@()ne.attachModel("RFA", bad), 'NeuralEmbedding:UnitOrder');
    t.verifyEqual(ne.Model{1}, previous);
    bad = model;
    bad.fitDiagnostics.converged = false;
    t.verifyError(@()ne.attachModel("RFA", bad), 'NeuralEmbedding:Nonconvergence');
    bad = model;
    bad.trainingTrialIDs = flip(s.trialIds);
    t.verifyError(@()ne.attachModel("RFA", bad), 'NeuralEmbedding:TrialIdentity');
    t.verifyError(@()ne.attachModel("RFA", model, 'Role', "outerFold"), ...
        'NeuralEmbedding:FitRole');
    t.verifyEqual(ne.Model{1}, previous);
end

function testFactoryAndPersistence(t)
    s = fixture();
    [model, counts] = fittedArea(s);
    fitRecord = struct('model', model, 'inference', embedding.infer(model, counts));
    ne = NeuralEmbedding.fromSessionFit(s, fitRecord, 'Area', "RFA", ...
        'Method', "PCA", 'SourceID', "analysis-run-01");
    t.verifyEqual(ne.Model{1}, model);
    filename = [tempname '.mat'];
    cleanup = onCleanup(@()delete(filename));
    save(filename, 'ne', '-v7.3');
    restored = load(filename, 'ne');
    t.verifyEqual(restored.ne.Model{1}, model);
    t.verifyEqual(restored.ne.E, ne.E, 'AbsTol', 1e-10);
    t.verifyEqual(restored.ne.ModelProvenance{1}.sourceID, "analysis-run-01");
end

function testValidationAndReporting(t)
    s = fixture();
    ne = NeuralEmbedding(s, 'fitOptions', struct('dimension', 2));
    ne.aMask = "RFA";
    p = struct('foldMode', 'random', 'outerFolds', 3, 'innerFolds', 2, ...
        'seed', 27, 'fitOptions', struct('transform', 'none'));
    % The CV facade uses the object's configured transform and trained-fold
    % preprocessing; the original fitted display model is not modified.
    cv = ne.validateEmbedding("PCA", [1 2], p);
    t.verifyEmpty(ne.Model{1});
    t.verifyEqual(numel(ne.ValidationResults), 1);
    t.verifyEqual(cv.summary, ne.ValidationResults{1}.validation.summary);
    rep = reporting.summarizeEmbeddingValidation(ne);
    t.verifyEqual(height(rep.outerFolds), 3);
    t.verifyEqual(height(rep.innerCandidates), 3*2*2);
    t.verifyEqual(height(rep.sessionSummaries), 1);
    t.verifyEqual(rep.sessionSummaries.nRequested(1), 3);
    t.verifyTrue(all(ismember(rep.innerCandidates.status, ...
        ["finite", "failed", "unknown"])));
    t.verifyError(@()ne.attachValidation(cv.summary, "RFA"), ...
        'NeuralEmbedding:ValidationSchema');
end

function testPreprocessingInvalidatesOldState(t)
    s = fixture();
    [model, ~] = fittedArea(s);
    ne = NeuralEmbedding(s, 'fitOptions', struct('dimension', 3));
    ne.aMask = "RFA";
    ne.attachModel("RFA", model);
    ne.MetricResults = {struct('CacheKey', "fixture", 'status', "valid", ...
        'valid', true, 'metadata', struct('Area', "RFA"))};
    old = ne.Model{1};
    ne.BinWidth = 40;
    t.verifyEmpty(ne.Model{1});
    t.verifyEqual(ne.MetricResults{1}.status, "stale");
    t.verifyFalse(ne.MetricResults{1}.valid);
    t.verifyNotEqual(ne.BinWidth, old.options.binWidthMs);
end

function testFrozenFigureTables(t)
    s = fixture();
    ne = NeuralEmbedding(s);
    ne.aMask = "RFA";
    cv = ne.validateEmbedding("PCA", [1 2], ...
        struct('foldMode', 'random', 'outerFolds', 3, 'innerFolds', 2, 'seed', 4));
    report = reporting.summarizeEmbeddingValidation(cv, 'Animal', "A16", ...
        'Session', "T5", 'Area', "RFA", 'Phase', "Post");
    t.verifyEqual(height(report.outerFolds), height(cv.summary));
    t.verifyEqual(report.outerFolds.mse, cv.summary.mse);
    t.verifyEqual(report.outerFolds.r2Event, cv.summary.r2Event);
    if ~(exist('gramm', 'class') == 8 || exist('gramm', 'file') == 2)
        t.verifyError(@()reporting.plotEmbeddingValidation(report), 'reporting:MissingGramm');
        return;
    end
    f = reporting.plotEmbeddingValidation(report, ...
        'Panels', ["performance", "selectedRank", "rankCoverage", ...
        "fitHealth", "sampling", "provenance"], 'Visible', "off");
    fields = fieldnames(f);
    cleaner = onCleanup(@()closeFigures(f));
    t.verifyEqual(numel(fields), 6);
    for kk = 1:numel(fields)
        t.verifyTrue(isgraphics(f.(fields{kk}).handle));
    end
end

function closeFigures(figures)
    names = fieldnames(figures);
    for kk = 1:numel(names)
        handle = figures.(names{kk}).handle;
        if isgraphics(handle)
            close(handle);
        end
    end
end

function testFilteredTrajectoriesAndVariableGrid(t)
    s = fixture();
    [model, ~] = fittedArea(s);
    ne = NeuralEmbedding(s, 'fitOptions', struct('dimension', 3));
    ne.aMask = "RFA";
    ne.attachModel("RFA", model);
    ne.cMask = "Failure";
    selected = find(ne.cMask);
    t.verifyEqual(numel(selected), 6);
    t.verifyEqual(numel(ne.E), 6);
    % A complete fitted object remains accessible after changing display
    % condition; the event Trial index stays an original-object index.
    t.verifyEqual(string(ne.Model{1}.method), "PCA");
    evt = struct('Ts', 0.2, 'Name', "grasp", 'Trial', selected(end));
    ne.addEvents(evt);
    t.verifyEqual(ne.Events(end).Trial, selected(end));
end

function testFAAndGPFAAttachment(t)
    s = fixture();
    keep = s.area == "RFA";
    counts = cellfun(@(x)x(keep, :), s.counts, 'UniformOutput', false);
    ne = NeuralEmbedding(s, 'fitOptions', struct('dimension', 2, 'binWidthMs', 20));
    ne.aMask = "RFA";
    for method = ["FA", "GPFA"]
        model = embedding.fit(counts, char(method), struct('dimension', 2, ...
            'binWidthMs', 20, 'unitIds', s.unitIds(keep), 'maxIterations', 50, ...
            'faMaxIterations', 100, 'tolerance', 1e-3));
        model.trainingTrialIDs = s.trialIds;
        if ~model.fitDiagnostics.converged
            % A nonconverged fit must never occupy the descriptive slot.
            t.verifyError(@()ne.attachModel("RFA", model), 'NeuralEmbedding:Nonconvergence');
            continue;
        end
        ne.attachModel("RFA", model);
        expected = embedding.infer(model, counts, [], s.unitIds(keep));
        t.verifyEqual(ne.E, expected.latent, 'AbsTol', 1e-10, char(method));
        t.verifyEqual(upper(string(ne.ModelProvenance{1}.method)), method);
    end
end

function testReportKeepsFailedCandidatesAndNegativeScores(t)
    s = fixture();
    ne = NeuralEmbedding(s);
    ne.aMask = "RFA";
    cv = ne.validateEmbedding("PCA", [1 2], ...
        struct('foldMode', 'random', 'outerFolds', 3, 'innerFolds', 2, 'seed', 9));
    % Mark one inner candidate as a failed fit and one outer score as negative.
    cv.folds{1}.innerScores(2, 1) = Inf;
    cv.folds{1}.innerErrors{2, 1} = 'synthetic non-convergence';
    cv.summary.r2Event(2) = -0.4;
    report = reporting.summarizeEmbeddingValidation(cv, 'Animal', "A16", ...
        'Session', "T5", 'Area', "RFA", 'Phase', "Pre");
    failed = report.innerCandidates.status == "failed";
    t.verifyEqual(nnz(failed), 1);
    t.verifyTrue(isinf(report.innerCandidates.mse(failed)));
    t.verifyEqual(report.outerFolds.r2Event(2), -0.4);
    t.verifyEqual(report.sessionSummaries.nRequested, 3);
end

function testExportRefusesExistingOutputs(t)
    s = fixture();
    ne = NeuralEmbedding(s);
    ne.aMask = "RFA";
    ne.validateEmbedding("PCA", [1 2], ...
        struct('foldMode', 'random', 'outerFolds', 3, 'innerFolds', 2, 'seed', 5));
    report = reporting.summarizeEmbeddingValidation(ne);
    folder = tempname;
    cleanup = onCleanup(@()rmdir(folder, 's'));
    manifest = reporting.exportEmbeddingValidation(report, [], folder);
    t.verifyTrue(isfile(fullfile(folder, 'outerFolds.csv')));
    t.verifyFalse(manifest.scientificallyValidated);
    t.verifyError(@()reporting.exportEmbeddingValidation(report, [], folder), ...
        'reporting:ExistingOutputs');
end
