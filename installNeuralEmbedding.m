function report = installNeuralEmbedding(opts)
% INSTALLNEURALEMBEDDING Install/check dependencies on MATLAB R2024a--R2026b.
%   installNeuralEmbedding installs core, figures, parallel and Python backends.
%   report = installNeuralEmbedding(Mode="check") performs an offline audit.
%   Python=false, Figures=false or Parallel=false select a smaller installation.
%   PythonExecutable selects a base interpreter; Environment selects the NE venv.
%   PythonSource is "auto", "matlab", or "python.org". Auto prefers an existing
%   compatible Python, then MATLAB's R2026b support package, then python.org.
%   ExtraRequirements adds requirement files for future Python extensions.
%   TorchBackend="default" preserves a compatible build; "cpu" or "cu124"
%   selects a build before MATLAB loads Python. CUDA needs a compatible NVIDIA
%   GPU/driver; setup verifies a small CUDA operation.
%   Prompt=false never waits for input; licensed products needing a manual
%   installation are reported as incomplete. Loaded Python is never terminated.
    arguments
        opts.Mode (1,1) string {mustBeMember(opts.Mode, ["install", "check"])} = "install"
        opts.Prompt (1,1) logical = ~batchStartupOptionUsed
        opts.Python (1,1) logical = true
        opts.Figures (1,1) logical = true
        opts.Parallel (1,1) logical = true
        opts.PythonExecutable (1,1) string = ""
        opts.Environment (1,1) string = ""
        opts.PythonSource (1,1) string {mustBeMember(opts.PythonSource, ...
            ["auto", "matlab", "python.org"])} = "auto"
        opts.ExtraRequirements string = strings(0,1)
        opts.TorchBackend (1,1) string {mustBeMember(opts.TorchBackend, ...
            ["default", "cpu", "cu124"])} = "default"
        opts.SavePath (1,1) logical = false
    end
    paths = setupNeuralEmbedding();
    root = paths.root;
    policy = installation.compatiblePython(version('-release'));
    dependencies = installation.manifest();
    if strlength(opts.Environment) == 0
        opts.Environment = fullfile(root, '.neuralembedding', 'venv');
    end
    features = "core";
    if opts.Figures, features(end+1) = "figures"; end
    if opts.Parallel, features(end+1) = "parallel"; end
    toolboxes = dependencies.toolboxes(ismember(dependencies.toolboxes.Feature, features), :);
    licensed = arrayfun(@(name)license('test', char(name)), toolboxes.License);
    toolboxes = installation.toolboxStatus(toolboxes, ver, licensed);
    if opts.Mode == "install" && opts.Prompt && any(~toolboxes.Ready)
        disp(toolboxes(:, {'Name', 'Installed', 'Licensed'}));
        fprintf('Missing licensed products must be installed through MathWorks Add-Ons or the MATLAB installer.\n');
        for ii = find(~toolboxes.Ready)'
            answer = input(sprintf('Open installation page for %s? [Y/n]: ', toolboxes.Name(ii)), 's');
            if isempty(answer) || startsWith(lower(answer), 'y')
                web(toolboxes.URL(ii), '-browser');
                input('Complete installation/sign-in, then press Return to recheck: ', 's');
            end
        end
        licensed = arrayfun(@(name)license('test', char(name)), toolboxes.License);
        toolboxes = installation.toolboxStatus(toolboxes(:, 1:5), ver, licensed);
    end
    files = dependencies.fileExchange(ismember(dependencies.fileExchange.Feature, features), :);
    files.Ready = false(height(files), 1);
    files.Status = repmat("missing", height(files), 1);
    files.Detail = strings(height(files), 1);
    for ii = 1:height(files)
        try
            if ~dependencyReady(files.Name(ii), files.Function(ii)) && opts.Mode == "install"
                installFileExchange(files(ii, :), root);
            end
            files.Ready(ii) = dependencyReady(files.Name(ii), files.Function(ii));
            if files.Ready(ii)
                files.Status(ii) = "ready";
                files.Detail(ii) = string(which(char(files.Function(ii))));
            end
        catch ex
            files.Status(ii) = "failed";
            files.Detail(ii) = string(ex.message);
        end
    end
    python = struct('status', "not-requested", 'ready', true);
    if opts.Python
        try
            python = installation.configurePython(root, policy, opts);
        catch ex
            python = struct('status', "failed", 'ready', false, 'message', string(ex.message));
        end
    end
    report = struct('schemaVersion', 1, 'matlabRelease', policy.release, ...
        'fileExchange', files, 'toolboxes', toolboxes, 'python', python, ...
        'ready', all(files.Ready) && all(toolboxes.Ready) && python.ready);
    if opts.Mode == "install"
        folder = fullfile(root, '.neuralembedding');
        if ~isfolder(folder), mkdir(folder); end
        fid = fopen(fullfile(folder, 'installation-report.json'), 'w');
        assert(fid >= 0, 'installation:Report', 'Cannot write installation report.');
        cleanup = onCleanup(@()fclose(fid));
        fprintf(fid, '%s\n', jsonencode(report, 'PrettyPrint', true));
        if opts.SavePath
            assert(savepath == 0, 'installation:Path', 'Could not save the MATLAB path.');
        end
    end
    disp(files(:, {'Name', 'Ready', 'Status', 'Detail'}));
    disp(toolboxes(:, {'Name', 'Installed', 'Licensed', 'Ready'}));
    disp(python);
    if nargout == 0
        assert(report.ready, 'installation:Incomplete', ...
            'Installation is incomplete. Resolve the reported items and rerun installNeuralEmbedding.');
    end
end

function ready = dependencyReady(name, functionName)
    ready = ~isempty(which(char(functionName)));
    if ready && name == "datahash"
        try
            performance.internal.requireDataHash();
        catch
            ready = false;
        end
    end
end

function installFileExchange(item, root)
    % File Exchange became an mpm repository in R2026b. Earlier mpm releases
    % only handled local/folder repositories; use published files there.
    if string(version('-release')) == "2026b"
        try
            mpminstall(item.Package, Prompt=false);
            if dependencyReady(item.Name, item.Function), return; end
        catch ex
            fprintf('mpm could not install %s; using its published download. %s\n', item.Name, ex.message);
        end
    end
    folder = fullfile(root, '.neuralembedding', 'matlab', item.Name);
    if ~isfolder(folder), mkdir(folder); end
    if item.Name == "datahash"
        websave(fullfile(folder, 'DataHash.m'), item.Download+"DataHash.m");
        websave(fullfile(folder, 'license.txt'), item.Download+"license.txt");
        if ismember(string(mexext), ["mexw64", "mexa64"])
            try
                websave(fullfile(folder, "DataHashCore."+mexext), item.Download+"DataHashCore."+mexext);
            catch
                fprintf('Optional DataHash accelerator unavailable; using native MATLAB.\n');
            end
        end
    else
        archive = fullfile(folder, 'download.zip');
        websave(archive, item.Download);
        unzip(archive, folder);
    end
    addpath(fullfile(folder, item.Subfolder));
    rehash;
end
