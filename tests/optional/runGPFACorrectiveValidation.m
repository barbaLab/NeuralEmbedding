function summary = runGPFACorrectiveValidation(outputDir, pythonExe, realSource)
% RUNGPFACORRECTIVEVALIDATION Fresh source-bound review evidence in a new folder.
%   Run from repository root. Private real-data objects/plots stay under
%   .gpfa-dev; only the source hash, subset description and status are exported.
    assert(~isfolder(outputDir), 'validation:Output', 'Use a new output directory.');
    mkdir(outputDir);
    root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    assert(strcmp(pwd, root), 'validation:Root', 'Run from the repository root.');
    config = struct('coreSuite', 'tests, IncludeSubfolders=false', ...
        'optionalSteps', 500, 'realSteps', 100, 'seed', 17);
    source = gpfaValidationSource(outputDir, config);
    started = tic;
    tests = runtests('tests', 'IncludeSubfolders', false);
    writetable(table(tests), fullfile(outputDir, 'matlab-tests.csv'));
    summary = struct('total', numel(tests), 'passed', sum([tests.Passed]), ...
        'failed', sum([tests.Failed]), 'incomplete', sum([tests.Incomplete]));
    assert(summary.failed == 0 && summary.incomplete == 0, 'validation:Tests', ...
        'Inspect matlab-tests.csv before accepting this source snapshot.');
    manifest = embedding.sourceManifest();
    analysis = struct([]);
    for ii = 1:height(manifest)
        file = manifest.path(ii);
        if endsWith(file, '.m') && ~startsWith(file, 'external/')
            analysis(end+1).file = file; %#ok<AGROW>
            analysis(end).findings = checkcode(char(file), '-id');
        end
    end
    writeJSON(fullfile(outputDir, 'code-analyzer.json'), analysis);
    pyenv('Version', pythonExe, 'ExecutionMode', 'OutOfProcess');
    pytestCommand = sprintf('"%s" -m pytest "%s" -q --junitxml="%s"', pythonExe, ...
        fullfile(root, 'python', 'tests'), fullfile(outputDir, 'python-tests.xml'));
    [pytestStatus, pytestOutput] = system(pytestCommand);
    assert(pytestStatus == 0, 'validation:PythonTests', 'Python bridge tests failed:\n%s', pytestOutput);
    addpath(fullfile(root, 'benchmarks'));
    summary.benchmark = run_gpfa_backends(fullfile(outputDir, 'benchmark'));
    privateDir = fullfile(root, '.gpfa-dev', 'corrective-real-'+string(datetime('now', 'Format', 'yyyyMMdd_HHmmss')));
    real = runGPFARealSmoke(realSource, privateDir);
    real = rmfield(real, {'sourceFile', 'animal', 'session', 'trialIDs', 'unitIDs'});
    real.source = source;
    writeJSON(fullfile(outputDir, 'real-smoke.json'), real);
    summary.totalSeconds = toc(started);
    summary.sourceRevision = source.sourceRevision;
    writeJSON(fullfile(outputDir, 'summary.json'), summary);
    finalizeGPFAEvidence(outputDir, source);
    fprintf('VALIDATION_PASS core=%d/%d\n', summary.passed, summary.total);
end

function writeJSON(file, value)
    fid = fopen(file, 'w');
    cleanup = onCleanup(@()fclose(fid));
    fprintf(fid, '%s\n', jsonencode(value, 'PrettyPrint', true));
end

