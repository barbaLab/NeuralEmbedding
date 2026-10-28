function results = run_all(outputDirectory)
% RUN_ALL Run meaningful numerical and integration tests; export diagnostics.
    if nargin < 1
        outputDirectory = fullfile(tempdir, 'neuralembedding_tests');
    end
    if ~isfolder(outputDirectory)
        mkdir(outputDirectory);
    end
    root = fileparts(fileparts(mfilename('fullpath')));
    addpath(root);
    results = runtests(fullfile(root, 'tests'), 'IncludeSubfolders', false);
    disp(table(results));
    save(fullfile(outputDirectory, 'test_results.mat'), 'results');
    writetable(table(results), fullfile(outputDirectory, 'test_results.csv'));
    assert(~any([results.Failed]), 'embedding:Tests', ...
        'Some tests failed. Check the exported results for explicitly skipped optional-toolbox checks.');
end
