%% Frozen fit and independent nested-validation workflow
% This is a synthetic smoke example, NOT an R03 scientific result.
% Requires NeuralEmbedding on path; gramm is required only for figures.
setupNeuralEmbedding;

stream = RandStream('mt19937ar', 'Seed', 311);
counts = cell(12, 1);
for ii = 1:12
    counts{ii} = randi(stream, [0, 6], 6, 30);
end

session = datareader.read(counts, struct('fs', 50, ...
    'area', repmat("RFA", 6, 1), 'unitIds', "unit" + string((1:6)'), ...
    'trialIds', "trial" + string((1:12)'), ...
    'groupIds', repelem("group" + string((1:6)'), 2), ...
    'animal', "demo", 'session', "S1"));

%% Fit once and attach the identical complete model
fitOptions = struct('dimension', 3, 'binWidthMs', 20, ...
    'unitIds', session.unitIds);
model = embedding.fit(session.counts, 'PCA', fitOptions);
model.trainingTrialIDs = session.trialIds;
fitRecord = struct('model', model);
ne = NeuralEmbedding.fromSessionFit(session, fitRecord, ...
    'Area', "RFA", 'Method', "PCA", 'SourceID', "synthetic-example");

%% Run nested CV independently; this does not overwrite the display fit
cvOptions = struct('foldMode', 'random', 'outerFolds', 3, ...
    'innerFolds', 2, 'seed', 311);
cv = ne.validateEmbedding("PCA", 1:3, cvOptions);
assert(isequal(cv.summary, ne.ValidationResults{1}.validation.summary));

%% Report from frozen records, never by refitting
report = reporting.summarizeEmbeddingValidation(ne);
disp(report.sessionSummaries);

if exist('gramm', 'class') == 8 || exist('gramm', 'file') == 2
    figs = ne.plotValidation('Panels', ["performance", "selectedRank", ...
        "rankCoverage", "fitHealth", "sampling", "provenance"]);
    % Use a new or empty path for each export.
    outputDir = fullfile(tempdir, 'ne_validation_synthetic_example');
    if ~isfolder(outputDir)
        manifest = reporting.exportEmbeddingValidation(report, figs, outputDir);
        disp(manifest);
    end
end

%% Restore the same embedded trajectories in a later MATLAB session
save(fullfile(tempdir, 'ne_validation_synthetic.mat'), 'ne', '-v7.3');
