function summary = runGPFACorrectiveValidation(outputDir, pythonExe, realSource, options)
% RUNGPFACORRECTIVEVALIDATION Fresh source-bound review evidence in a new folder.
%   Run from repository root. Private real-data objects/plots stay under
%   .gpfa-dev; only the source hash, subset description and status are exported.
%   Supports R2024a--R2026b with a compatible interpreter. RequireCUDA=true
%   requires full GPU coverage; CPU runs retain explicit CUDA skip records.
    arguments
        outputDir
        pythonExe
        realSource
        options.RequireCUDA (1,1) logical = false
        options.Concurrency (1,1) logical = false
        options.SharedGPU (1,1) logical = false
        options.GPUDevices (1,:) double = 0
        options.QualificationBudgets (1,:) double {mustBeInteger, mustBePositive} = [500 1500]
    end
    root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    assert(~isempty(options.QualificationBudgets) && issorted(options.QualificationBudgets) && ...
        numel(unique(options.QualificationBudgets)) == numel(options.QualificationBudgets), ...
        'validation:Budget', 'QualificationBudgets must be nonempty, increasing and distinct.');
    assert(~options.SharedGPU || (options.Concurrency && options.RequireCUDA), ...
        'validation:Options', 'SharedGPU requires Concurrency=true and RequireCUDA=true.');
    if options.Concurrency
        execution.gpfaOptions(struct('GPUDevices', options.GPUDevices));
    end
    assert(strcmp(pwd, root), 'validation:Root', 'Run from the repository root.');
    assert(~isfolder(outputDir) && ~isfile(outputDir), 'validation:Output', 'Use a new output directory.');
    assert(isfile(realSource), 'validation:RealSource', 'Real-data source file is missing.');
    policy = installation.compatiblePython(version('-release'));
    environment = installation.pythonProbe(pythonExe, root, ["verify", ...
        "--requirements", fullfile(root, 'python', 'requirements-gpfa.txt'), ...
        "--requirements", fullfile(root, 'python', 'requirements-validation.txt'), ...
        "--backend-dir", fullfile(root, 'python'), "--verify-gpfa"]);
    [valid, reason] = installation.validPython(environment.interpreter, policy);
    assert(valid, 'validation:PythonCompatibility', '%s', reason);
    assert(~options.RequireCUDA || environment.backends.cudaAvailable, ...
        'validation:CUDA', 'CUDA coverage was required, but the selected environment cannot use CUDA.');
    configured = pyenv;
    same = strcmp(replace(string(configured.Executable), '\', '/'), replace(string(pythonExe), '\', '/'));
    if ispc, same = strcmpi(replace(string(configured.Executable), '\', '/'), replace(string(pythonExe), '\', '/')); end
    assert(configured.Status ~= "Loaded" || (same && configured.ExecutionMode == "OutOfProcess"), ...
        'validation:RestartPython', 'Restart MATLAB before changing the loaded Python environment.');
    if configured.Status ~= "Loaded"
        pyenv('Version', pythonExe, 'ExecutionMode', 'OutOfProcess');
    end
    embedding.checkGPFAEnvironment(pythonExe);
    mkdir(outputDir);
    config = struct('coreSuite', 'tests, IncludeSubfolders=false', ...
        'optionalSteps', 500, 'realSteps', 100, 'seed', 17, ...
        'matlabRelease', policy.release, 'pythonVersion', environment.interpreter.version, ...
        'pythonExe', string(pythonExe), 'requireCUDA', options.RequireCUDA, ...
        'concurrency', options.Concurrency, 'sharedGPU', options.SharedGPU, 'gpuDevices', options.GPUDevices, ...
        'qualificationBudgets', options.QualificationBudgets);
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
    pytestCommand = installation.command(pythonExe, ["-m", "pytest", ...
        fullfile(root, 'python', 'tests'), "-q", "--junitxml="+string(fullfile(outputDir, 'python-tests.xml'))]);
    [pytestStatus, pytestOutput] = system(pytestCommand, '-echo');
    assert(pytestStatus == 0, 'validation:PythonTests', 'Python bridge tests failed:\n%s', pytestOutput);
    coverageFile = fullfile(outputDir, 'python-coverage.json');
    command = installation.command(pythonExe, [fullfile(root, 'python', 'ne_validation.py'), ...
        fullfile(outputDir, 'python-tests.xml'), "--report", coverageFile, ...
        "--cuda-available", string(double(environment.backends.cudaAvailable)), ...
        "--require-cuda", string(double(options.RequireCUDA))]);
    [coverageStatus, coverageOutput] = system(command);
    assert(coverageStatus == 0, 'validation:PythonCoverage', '%s', coverageOutput);
    summary.python = jsondecode(fileread(coverageFile));
    addpath(fullfile(root, 'benchmarks'));
    summary.benchmark = run_gpfa_backends(fullfile(outputDir, 'benchmark'));
    assert(logical(summary.benchmark.cuda.tested) == logical(environment.backends.cudaAvailable), ...
        'validation:CUDACoverage', 'Benchmark CUDA coverage differs from the preflight environment.');
    privateParent = fullfile(root, '.gpfa-dev');
    if ~isfolder(privateParent), mkdir(privateParent); end
    privateDir = string(tempname(privateParent))+"-real-smoke";
    real = runGPFARealSmoke(realSource, privateDir);
    real = rmfield(real, {'sourceFile', 'animal', 'session', 'trialIDs', 'unitIDs'});
    real.source = source;
    writeJSON(fullfile(outputDir, 'real-smoke.json'), real);
    summary.fitQualification = runGPFAFitQualification(fullfile(outputDir, 'fit-qualification'), string(realSource), ...
        RequireCUDA=options.RequireCUDA, Budgets=options.QualificationBudgets, GPUDevice=options.GPUDevices(1));
    if options.Concurrency
        summary.concurrency = runGPFAConcurrencyValidation(fullfile(outputDir, 'concurrency'), string(pythonExe), ...
            RequireCUDA=options.RequireCUDA, SharedGPU=options.SharedGPU, GPUDevices=options.GPUDevices, ...
            MaxIterations=max(options.QualificationBudgets), RequireAccepted=true);
    end
    summary.totalSeconds = toc(started);
    summary.sourceRevision = source.sourceRevision;
    writeJSON(fullfile(outputDir, 'summary.json'), summary);
    finalizeGPFAEvidence(outputDir, source);
    fprintf('VALIDATION_PASS core=%d/%d Python=%d/%d skipped=%d (%s)\n', ...
        summary.passed, summary.total, summary.python.passed, summary.python.total, ...
        summary.python.skippedCount, summary.python.scope);
end

function writeJSON(file, value)
    fid = fopen(file, 'w');
    cleanup = onCleanup(@()fclose(fid));
    fprintf(fid, '%s\n', jsonencode(value, 'PrettyPrint', true));
end

