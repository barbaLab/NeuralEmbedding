function [NE, run, report] = ne_array_workflow(outDir, drawFigures)
% ne_array_workflow Demonstrate session arrays and frozen-model reconstruction.
%   [NE, run, report] = ne_array_workflow(newOutDir, drawFigures) creates
%   synthetic counts, validates both sessions and saves fitted objects plus
%   report/source tables. drawFigures defaults to true and requires gramm.
%   A false value runs the same numerical workflow without graphics.
    if nargin < 1
        outDir = tempname;
    end
    if nargin < 2
        drawFigures = true;
    end
    validateattributes(drawFigures, {'logical'}, {'scalar'});
    setupNeuralEmbedding;

    %% Build one object per session
    stream = RandStream('mt19937ar', 'Seed', 20261105);
    counts = cell(12, 1);
    for ii = 1:numel(counts)
        counts{ii} = randi(stream, [0 5], 6, 24);
    end
    data = datareader.read(counts, struct('fs', 50, 'animal', "synthetic", ...
        'session', "baseline", 'area', repmat("A", 6, 1), ...
        'unitIds', "unit"+string((1:6)'), 'trialIds', "trial"+string((1:12)'), ...
        'groupIds', repelem("group"+string((1:6)'), 2)));
    a = NeuralEmbedding(data);
    a.Meta.Phase = "Pre";
    data.session = "after";
    b = NeuralEmbedding(data);
    b.Meta.Phase = "Post";
    NE = [a; b];

    %% Validate through the existing headless scheduler
    cfg = execution.config(struct('methods', "PCA", 'dimensions', [1 2], ...
        'binWidthMs', 20, 'outerFolds', 3, 'innerFolds', 2, ...
        'foldMode', 'random', 'seed', 19));
    run = validateNE(NE, cfg, fullfile(outDir, 'validation'));
    assert(strcmp(run.execution.status, 'complete'), ...
        'example:Validation', 'Inspect the preserved job errors before reconstruction.');

    %% Restore the fitted sessions without a second fit
    inputs = load(fullfile(outDir, 'validation', 'inputs.mat'), 'sessions');
    for ii = 1:numel(NE)
        records = run.results{ii, 1};  % execution.record structs of session ii, area A
        model = records{cellfun(@(r)r.kind == "model" && r.options.method == "PCA", records)};
        NE(ii) = NeuralEmbedding.fromSessionFit(inputs.sessions(ii), model.payload, ...
            'Area', "A", 'SourceID', string(run.execution.manifest.runId));
    end
    attachRun(NE, run);
    save(fullfile(outDir, 'sessions.mat'), 'NE', '-v7.3');

    %% Report frozen numerical records
    report = reporting.summarize(run);
    figures = [];
    if drawFigures
        figures = reporting.plot(report, 'Visible', "off");
    end
    manifest = reporting.export(report, figures, fullfile(outDir, 'report'));
    disp(report.sessionSummaries);
    disp(manifest.warnings);
end
