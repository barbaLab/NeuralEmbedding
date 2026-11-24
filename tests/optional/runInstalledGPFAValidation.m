function result = runInstalledGPFAValidation(realSource, options)
% RUNINSTALLEDGPFAVALIDATION Preflight/run validation on R2024a--R2026b.
%   PreflightOnly=true checks without launching the long validation. Setup=true
%   explicitly installs missing dependencies and pytest in an NE-owned venv.
%   Environment overrides automatic compatible-environment selection.
%   RequireCUDA=false permits CPU evidence with only the known CUDA tests
%   skipped. RequireCUDA=true rejects missing GPU coverage. No Python session
%   is terminated, and every full validation uses a new output directory.
    arguments
        realSource (1,1) string
        options.PreflightOnly (1,1) logical = true
        options.Setup (1,1) logical = false
        options.Environment (1,1) string = ""
        options.RequireCUDA (1,1) logical = false
        options.Concurrency (1,1) logical = false
        options.SharedGPU (1,1) logical = false
        options.GPUDevices (1,:) double = 0
        options.QualificationBudgets (1,:) double {mustBeInteger, mustBePositive} = [500 1500]
        options.TorchBackend (1,1) string {mustBeMember(options.TorchBackend, ...
            ["default", "cpu", "cu124"])} = "default"
        options.Launcher (1,1) string = ""
    end
    root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    assert(~options.SharedGPU || (options.Concurrency && options.RequireCUDA), ...
        'validation:Options', 'SharedGPU requires Concurrency=true and RequireCUDA=true.');
    if options.Concurrency
        execution.gpfaOptions(struct('GPUDevices', options.GPUDevices));
    end
    oldFolder = pwd;
    oldPath = path;
    cleanup = onCleanup(@()restoreSession(oldFolder, oldPath));
    cd(root);
    setupNeuralEmbedding;
    installation.compatiblePython(version('-release'));
    launcherSource = "";
    if strlength(options.Launcher) > 0, launcherSource = string(fileread(options.Launcher)); end
    plan = chooseEnvironment(root, options.Environment);
    environment = plan.environment;
    if ispc, suffix = fullfile('Scripts', 'python.exe'); else, suffix = fullfile('bin', 'python'); end
    pythonExe = fullfile(environment, suffix);
    requirements = fullfile(root, 'python', 'requirements-validation.txt');
    audit = installNeuralEmbedding(Mode="check", Python=plan.reuse, Environment=environment, ...
        TorchBackend=options.TorchBackend, Prompt=false);
    [pytestOK, pytestVersion] = checkPytest(pythonExe);
    if options.Setup && (~audit.ready || ~plan.reuse || ~pytestOK)
        audit = installNeuralEmbedding(Environment=environment, ExtraRequirements=requirements, ...
            TorchBackend=options.TorchBackend, Prompt=false);
        plan = chooseEnvironment(root, environment);
        [pytestOK, pytestVersion] = checkPytest(pythonExe);
    end
    pythonReady = plan.reuse && isfield(audit.python, 'interpreter') && audit.python.ready;
    hasCUDA = false;
    pythonVersion = "not installed";
    if pythonReady
        hasCUDA = logical(audit.python.backends.cudaAvailable);
        pythonVersion = string(audit.python.interpreter.version);
    end
    configured = pyenv;
    same = strcmp(replace(string(configured.Executable), '\', '/'), replace(string(pythonExe), '\', '/'));
    if ispc, same = strcmpi(replace(string(configured.Executable), '\', '/'), replace(string(pythonExe), '\', '/')); end
    restartRequired = configured.Status == "Loaded" && (~same || configured.ExecutionMode ~= "OutOfProcess");
    result = struct('ready', audit.ready && pythonReady && pytestOK && isfile(realSource) && ...
        (~options.RequireCUDA || hasCUDA) && ~restartRequired, ...
        'matlabRelease', string(version('-release')), 'pythonExe', pythonExe, 'pythonVersion', pythonVersion, ...
        'pytestAvailable', pytestOK, 'pytestVersion', pytestVersion, 'cudaAvailable', hasCUDA, ...
        'requireCUDA', options.RequireCUDA, 'pythonRestartRequired', restartRequired, ...
        'realSourceExists', isfile(realSource), 'plan', plan, 'environmentAudit', audit);
    fprintf('\nPREFLIGHT: MATLAB R%s, Python %s\n%s\n', result.matlabRelease, pythonVersion, pythonExe);
    fprintf('ready=%d; pytest=%d; CUDA=%d; restart needed=%d\n', result.ready, pytestOK, hasCUDA, restartRequired);
    if ~pythonReady || ~pytestOK
        fprintf('Use Setup=true to prepare the compatible NE environment and validation tools.\n');
    end
    if options.RequireCUDA && ~hasCUDA
        fprintf('CUDA was required. Install a compatible CUDA PyTorch wheel or use RequireCUDA=false for CPU evidence.\n');
    elseif ~hasCUDA
        fprintf('Coverage will be CPU only; the two unavailable CUDA tests will be recorded as skipped.\n');
    end
    if options.PreflightOnly
        fprintf('Preflight only: the long validation has not been started.\n');
        return;
    end
    assert(result.ready, 'validation:Preflight', 'Resolve the reported prerequisites before starting validation.');
    parent = fullfile(root, 'docs', 'validation', 'gpfa-backends', 'runs');
    if ~isfolder(parent), mkdir(parent); end
    [~, unique] = fileparts(tempname(parent));
    name = "final-"+result.matlabRelease+"-py"+replace(pythonVersion, '.', '')+"-"+unique;
    outputDir = fullfile(parent, name);
    logFile = fullfile(root, '.gpfa-dev', name+".txt");
    if ~isfolder(fileparts(logFile)), mkdir(fileparts(logFile)); end
    fprintf('New output directory: %s\n', outputDir);
    try
        summary = runGPFACorrectiveValidation(outputDir, pythonExe, realSource, RequireCUDA=options.RequireCUDA, ...
            Concurrency=options.Concurrency, SharedGPU=options.SharedGPU, GPUDevices=options.GPUDevices, ...
            QualificationBudgets=options.QualificationBudgets);
        writeJSON(fullfile(outputDir, 'launcher-preflight.json'), result);
        writeJSON(fullfile(outputDir, 'launcher-options.json'), options);
        if strlength(launcherSource) > 0
            writeText(fullfile(outputDir, 'validation-launcher.m'), launcherSource);
        end
        record = jsondecode(fileread(fullfile(outputDir, 'run-record.json')));
        finalizeGPFAEvidence(outputDir, record);
        result.summary = summary;
        result.outputDirectory = outputDir;
        writeText(logFile, sprintf('DONE core=%d/%d Python=%d/%d skipped=%d (%s)\n%s', ...
            summary.passed, summary.total, summary.python.passed, summary.python.total, ...
            summary.python.skippedCount, summary.python.scope, outputDir));
    catch ex
        writeText(logFile, getReport(ex, 'extended', 'hyperlinks', 'off'));
        rethrow(ex);
    end
end

function plan = chooseEnvironment(root, explicit)
    if strlength(explicit) > 0
        folders = explicit;
    else
        folders = strings(0,1);
        recordFile = fullfile(root, '.neuralembedding', 'installation-report.json');
        if isfile(recordFile)
            record = jsondecode(fileread(recordFile));
            if isfield(record, 'python') && isfield(record.python, 'environment')
                folders(end+1,1) = string(record.python.environment);
            end
        end
        releases = installation.manifest().releases;
        managed = fullfile(root, '.neuralembedding', 'validation', "matlab-"+releases(:));
        folders = [folders; string(fullfile(root, '.neuralembedding', 'venv')); managed];
        folders = unique(folders, 'stable');
    end
    facts = cell(numel(folders),1);
    if ispc, suffix = fullfile('Scripts', 'python.exe'); else, suffix = fullfile('bin', 'python'); end
    for ii = 1:numel(folders)
        executable = fullfile(folders(ii), suffix);
        if isfile(executable)
            try
                facts{ii} = installation.pythonProbe(executable, root, "probe");
            catch
                facts{ii} = [];
            end
        end
    end
    plan = installation.validationEnvironment(version('-release'), root, folders, facts);
    if strlength(explicit) > 0 && ~plan.reuse
        assert(isempty(facts{1}), 'validation:PythonCompatibility', ...
            'The explicit Environment is incompatible: %s', plan.reasons(1));
        plan.environment = explicit;
    end
end

function [ready, version] = checkPytest(executable)
    ready = false;
    version = "not installed";
    if isfile(executable)
        [status, output] = system(installation.command(executable, ["-m", "pytest", "--version"]));
        ready = status == 0 && strtrim(string(output)) == "pytest 8.3.5";
        version = strtrim(string(output));
    end
end

function writeJSON(file, value)
    writeText(file, jsonencode(value, 'PrettyPrint', true));
end

function writeText(file, text)
    fid = fopen(file, 'w');
    assert(fid >= 0, 'validation:Log', 'Cannot write %s.', file);
    cleanup = onCleanup(@()fclose(fid));
    fprintf(fid, '%s\n', text);
end

function restoreSession(folder, previousPath)
    cd(folder);
    path(previousPath);
end
