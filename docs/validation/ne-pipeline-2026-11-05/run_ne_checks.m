function evidence = run_ne_checks(root, outDir)
% run_ne_checks Run MATLAB regression, custom-adapter and Code Analyzer checks.
%   root is the NeuralEmbedding checkout. outDir must be new and outside it.
%   Optional process/gramm tests report incomplete status when unavailable;
%   the synthetic example draws/exports all panels only when gramm is present.
    assert(~isfolder(outDir) && ~isfile(outDir), ...
        'verification:Output', 'Use a new evidence directory outside the checkout.');
    mkdir(outDir);
    addpath(root);
    setupNeuralEmbedding;
    addpath(fullfile(root, 'tests'));
    core = run_all(fullfile(outDir, 'core'));
    custom = runtests(fullfile(root, 'custom', 'tests', 'testR03Study.m'));
    writetable(table(custom), fullfile(outDir, 'custom_tests.csv'));

    fileList = fullfile(root, 'docs', 'validation', 'ne-pipeline-2026-11-05', ...
        'changed_matlab_files.txt');
    files = splitlines(string(fileread(fileList)));
    files = files(strlength(files) > 0);
    analyzer = cell(numel(files), 1);
    for ii = 1:numel(files)
        analyzer{ii} = checkcode(fullfile(root, files(ii)), '-id');
    end
    counts = cellfun(@numel, analyzer);
    writetable(table(files, counts), fullfile(outDir, 'analyzer_counts.csv'));
    save(fullfile(outDir, 'analyzer.mat'), 'files', 'analyzer');

    drawFigures = exist('gramm', 'class') == 8 || exist('gramm', 'file') == 2;
    addpath(fullfile(root, 'examples'));
    ne_array_workflow(fullfile(outDir, 'example'), logical(drawFigures));
    evidence = struct('createdUTC', string(datetime('now', 'TimeZone', 'UTC')), ...
        'matlabVersion', string(version), 'source', embedding.sourceManifest(), ...
        'grammPath', string(which('gramm')), 'grammExampleRan', logical(drawFigures), ...
        'nCore', numel(core), 'nCustom', numel(custom), ...
        'nFailed', nnz([core.Failed])+nnz([custom.Failed]), ...
        'nIncomplete', nnz([core.Incomplete])+nnz([custom.Incomplete]), ...
        'scientificallyValidated', false);
    save(fullfile(outDir, 'verification.mat'), 'evidence', 'core', 'custom');
    assert(evidence.nFailed == 0, 'verification:Failed', 'Inspect the recorded MATLAB failures.');
end
