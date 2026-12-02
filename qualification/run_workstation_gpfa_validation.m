%% Workstation GPFA setup and full validation, including shared-GPU fits
% Edit the two required paths below, then run this WHOLE script in a fresh
% MATLAB session. Requires the updated NeuralEmbedding concurrency checkpoint.
% Supports the installer's R2024a--R2026b compatibility rules. Internet access
% is needed for installation. GPU sharing requires a compatible NVIDIA GPU.
% This script has not been executed locally; validation belongs on the workstation.

%% EDIT THESE TWO PATHS
workstationSettings.repoRoot = "C:\Work\NeuralEmbedding";
workstationSettings.dataFile = "C:\Data\NE_prepost_gpfa.mat";

%% Optional settings
% Zero-based PyTorch-visible GPU ordinal. Both concurrent fits use THIS GPU.
workstationSettings.gpuIndex = 0;
% Fresh fits may retry once at the larger budget; failure is never auto-accepted.
workstationSettings.qualificationBudgets = [500 1500];
% Empty paths select release-specific Python and unique logs inside the repo.
workstationSettings.environment = "";
workstationSettings.logRoot = "";
% Set false only when dependencies are already installed in that environment.
workstationSettings.installDependencies = true;
% An optional existing base Python executable for the installer; empty = auto.
workstationSettings.pythonBaseExecutable = "";
% Batch MATLAB never waits for toolbox installation prompts.
workstationSettings.promptForToolboxes = ~batchStartupOptionUsed;

%% Run all stages; failures propagate to MATLAB (including batch exit status)
workstationLauncher = string(mfilename('fullpath')) + ".m";
workstationResult = runWorkstationGPFA(workstationSettings, workstationLauncher);

function result = runWorkstationGPFA(settings, launcherFile)
    validateattributes(settings.gpuIndex, {'numeric'}, ...
        {'scalar', 'real', 'finite', 'integer', 'nonnegative'});
    validateattributes(settings.installDependencies, {'logical'}, {'scalar'});
    validateattributes(settings.promptForToolboxes, {'logical'}, {'scalar'});
    assert(isfolder(settings.repoRoot) && ...
        isfile(fullfile(settings.repoRoot, 'installNeuralEmbedding.m')), ...
        'workstation:Repository', 'Edit repoRoot to the updated NeuralEmbedding repository.');
    assert(isfile(settings.dataFile), 'workstation:Data', ...
        'Edit dataFile to the existing NE_prepost_gpfa.mat source.');
    [found, attributes] = fileattrib(settings.repoRoot);
    assert(found, 'workstation:Repository', 'Cannot resolve repoRoot.');
    settings.repoRoot = string(attributes.Name);
    [found, attributes] = fileattrib(settings.dataFile);
    assert(found, 'workstation:Data', 'Cannot resolve dataFile.');
    settings.dataFile = string(attributes.Name);

    oldFolder = pwd;
    oldPath = path;
    sessionCleanup = onCleanup(@()restoreSession(oldFolder, oldPath)); %#ok<NASGU>
    cd(settings.repoRoot);
    addpath(settings.repoRoot);
    setupNeuralEmbedding;
    addpath(fullfile(settings.repoRoot, 'qualification'));
    required = ["installNeuralEmbedding", "runInstalledGPFAValidation", ...
        "runGPFAConcurrencyValidation", "embedding.fitGPFABatch", "execution.gpfaOptions"];
    rootPrefix = replace(settings.repoRoot, '\', '/') + "/";
    for name = required
        resolved = replace(string(which(char(name))), '\', '/');
        if ispc, inside = startsWith(lower(resolved), lower(rootPrefix));
        else, inside = startsWith(resolved, rootPrefix); end
        assert(inside, 'workstation:SourcePath', ...
            '%s is missing or resolves outside repoRoot. Install the updated source files first.', name);
    end

    policy = installation.compatiblePython(version('-release'));
    if strlength(settings.environment) == 0
        settings.environment = fullfile(settings.repoRoot, '.neuralembedding', ...
            'validation', "matlab-" + policy.release);
    end
    if strlength(settings.logRoot) == 0
        settings.logRoot = fullfile(settings.repoRoot, 'test-results');
    end
    if ~isfolder(settings.logRoot), mkdir(settings.logRoot); end
    logDir = string(tempname(settings.logRoot)) + "-gpfa-" + policy.release;
    mkdir(logDir);
    diary(char(fullfile(logDir, 'validation.log')));
    diaryCleanup = onCleanup(@()diary('off')); %#ok<NASGU>
    state = struct('status', "running", 'phase', "startup", ...
        'startedUTC', utcNow(), 'updatedUTC', utcNow(), 'finishedUTC', "", ...
        'matlabRelease', policy.release, 'matlabVersion', string(version), ...
        'logDirectory', logDir, 'validationDirectory', "");
    saveState(logDir, settings, state);
    if isfile(launcherFile)
        copyfile(launcherFile, fullfile(logDir, 'workstation-launcher.m'));
    end
    fprintf('Workstation GPFA validation\nMATLAB R%s\nRepository: %s\nLogs: %s\n', ...
        policy.release, settings.repoRoot, logDir);
    fprintf('Shared-GPU validation is REQUIRED on visible CUDA device %d.\n', settings.gpuIndex);

    try
        configured = pyenv;
        assert(configured.Status ~= "Loaded", 'workstation:FreshSession', ...
            'Restart MATLAB before running this script. It does not replace a loaded Python host.');
        if exist('gcp', 'file') ~= 0
            existingPool = gcp('nocreate');
            assert(isempty(existingPool), 'workstation:FreshPool', ...
                'A worker pool already exists. Finish its work and restart MATLAB before this script.');
        end

        state.phase = "installation";
        saveState(logDir, settings, state);
        if settings.installDependencies
            installReport = installNeuralEmbedding( ...
                Environment=settings.environment, ...
                PythonExecutable=settings.pythonBaseExecutable, ...
                TorchBackend="cu124", Prompt=settings.promptForToolboxes, ...
                ExtraRequirements=fullfile(settings.repoRoot, 'python', 'requirements-validation.txt'));
        else
            installReport = installNeuralEmbedding(Mode="check", ...
                Environment=settings.environment, TorchBackend="cu124", Prompt=false, ...
                ExtraRequirements=fullfile(settings.repoRoot, 'python', 'requirements-validation.txt'));
        end
        save(fullfile(logDir, 'installation-report.mat'), 'installReport', '-v7.3');
        assert(installReport.ready, 'workstation:Installation', ...
            'Installation/audit is incomplete. Inspect installation-report.mat and validation.log.');

        state.phase = "preflight";
        saveState(logDir, settings, state);
        preflight = runInstalledGPFAValidation(settings.dataFile, ...
            Environment=settings.environment, Setup=false, RequireCUDA=true, ...
            Concurrency=true, SharedGPU=true, GPUDevices=settings.gpuIndex);
        save(fullfile(logDir, 'preflight.mat'), 'preflight', '-v7.3');
        assert(preflight.ready, 'workstation:Preflight', ...
            'Preflight is not ready. Inspect preflight.mat and validation.log.');

        state.phase = "initial-checks";
        saveState(logDir, settings, state);
        initialTests = runtests({ ...
            fullfile(char(settings.repoRoot), 'tests', 'testGPFAConcurrency.m'), ...
            fullfile(char(settings.repoRoot), 'tests', 'testInstallation.m'), ...
            fullfile(char(settings.repoRoot), 'tests', 'testValidationSetup.m')});
        disp(table(initialTests));
        save(fullfile(logDir, 'initial-tests.mat'), 'initialTests', '-v7.3');
        assert(~isempty(initialTests) && all([initialTests.Passed]), 'workstation:InitialChecks', ...
            'Initial checks failed or were incomplete. Inspect initial-tests.mat.');

        state.phase = "worker-pool";
        saveState(logDir, settings, state);
        assert(license('test', 'Distrib_Computing_Toolbox'), 'workstation:Parallel', ...
            'A licensed Parallel Computing Toolbox is required.');
        assert(isempty(gcp('nocreate')), 'workstation:FreshPool', ...
            'Unexpected worker pool before validation. Restart MATLAB rather than replacing active work.');
        parpool('Processes', 2);

        state.phase = "full-validation";
        saveState(logDir, settings, state);
        result = runInstalledGPFAValidation(settings.dataFile, ...
            Environment=settings.environment, Setup=false, PreflightOnly=false, ...
            RequireCUDA=true, Concurrency=true, SharedGPU=true, ...
            GPUDevices=settings.gpuIndex, Launcher=launcherFile, ...
            QualificationBudgets=settings.qualificationBudgets);
        state.validationDirectory = string(result.outputDirectory);
        save(fullfile(logDir, 'validation-result.mat'), 'result', 'preflight', 'installReport', '-v7.3');

        state.phase = "acceptance-checks";
        saveState(logDir, settings, state);
        assert(result.summary.failed == 0 && result.summary.incomplete == 0 && ...
            result.summary.passed == result.summary.total, 'workstation:CoreValidation', ...
            'Full MATLAB validation did not pass.');
        assert(result.summary.python.failed == 0 && result.summary.python.skippedCount == 0, ...
            'workstation:PythonValidation', 'Required Python/CUDA tests failed or were skipped.');
        assert(result.summary.benchmark.cuda.tested, 'workstation:CUDAValidation', ...
            'The benchmark did not exercise CUDA.');
        concurrency = result.summary.concurrency;
        assert(strcmp(result.summary.fitQualification.status, 'passed') && ...
            all([result.summary.fitQualification.cases.accepted]), 'workstation:FitAcceptance', ...
            'Every requested synthetic/real-subset backend must pass numerical fit acceptance.');
        assert(strcmp(concurrency.status, 'passed') && concurrency.checks.gpuExclusive && ...
            concurrency.checks.gpuShared, 'workstation:SharedGPUValidation', ...
            'Exclusive and shared-GPU concurrency checks must both pass.');
        state.phase = "complete";
        state.status = "passed";
        state.finishedUTC = utcNow();
        saveState(logDir, settings, state);
        fprintf('\nWORKSTATION_VALIDATION_PASS\nShared-GPU fits: passed\n');
        fprintf('Validation output: %s\nLauncher logs: %s\n', result.outputDirectory, logDir);
        fprintf('Numerical fit acceptance passed for these fixtures; each analysis fit still needs its own acceptance check.\n');
    catch ex
        state.status = "failed";
        state.finishedUTC = utcNow();
        state.errorIdentifier = string(ex.identifier);
        state.errorMessage = string(ex.message);
        failureReport = getReport(ex, 'extended', 'hyperlinks', 'off');
        try
            saveState(logDir, settings, state);
            writeFailure(fullfile(logDir, 'failure.txt'), failureReport);
        catch loggingError
            fprintf(2, 'Could not save all failure details: %s\n', loggingError.message);
        end
        fprintf(2, '\nWORKSTATION_VALIDATION_FAILED during %s\n%s\n', state.phase, failureReport);
        fprintf(2, 'Preserve logs: %s\nWait for worker/GPU work to stop before restarting.\n', logDir);
        rethrow(ex);
    end
end

function saveState(logDir, settings, state)
    state.updatedUTC = utcNow();
    save(fullfile(logDir, 'workstation-state.mat'), 'state', 'settings', '-v7');
end

function writeFailure(file, report)
    fid = fopen(file, 'w');
    assert(fid >= 0, 'workstation:Log', 'Cannot write failure report.');
    closer = onCleanup(@()fclose(fid)); %#ok<NASGU>
    fprintf(fid, '%s\n', report);
end

function value = utcNow()
    value = string(datetime('now', 'TimeZone', 'UTC', ...
        'Format', 'yyyy-MM-dd''T''HH:mm:ss.SSSXXX'));
end

function restoreSession(folder, previousPath)
    cd(folder);
    path(previousPath);
end
