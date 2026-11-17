function results = run_gpfa_backends(outputDir)
% RUN_GPFA_BACKENDS Small matched workload with integrated numerical checks.
%   Requires explicitly configured pyenv and optional Python dependencies.
%   No installation time is measured. Wall time includes data conversion and
%   inference; budgets are matched, convergence is not. No speed ranking claim.
    root = fileparts(fileparts(mfilename('fullpath')));
    oldPath = path;
    cleanup = onCleanup(@()path(oldPath));
    addpath(fullfile(root, 'tests', 'optional'));
    results = runGPFAIntegration(outputDir);
    results.hardware = struct('computer', computer, 'matlab', version, ...
        'processor', getenv('PROCESSOR_IDENTIFIER'), ...
        'logicalProcessors', getenv('NUMBER_OF_PROCESSORS'), ...
        'matlabMaxThreads', maxNumCompThreads, ...
        'cpuPeakMemory', 'not measured', 'gpu', results.environment.gpu);
    if ispc
        [status, name] = system('powershell -NoProfile -Command "(Get-ItemProperty -Path ''HKLM:\HARDWARE\DESCRIPTION\System\CentralProcessor\0'' -Name ProcessorNameString).ProcessorNameString"');
        if status == 0
            results.hardware.cpuModel = strtrim(name);
        end
    end
    results.timingScope = 'one fit + training inference + boundary transfer; no installation; no warmup exclusion';
    results.comparisonLimit = 'same data, nominal rank and maximum steps; different objectives and convergence';
    save(fullfile(outputDir, 'benchmark.mat'), 'results', '-v7');
    fid = fopen(fullfile(outputDir, 'benchmark.json'), 'w');
    fileCleanup = onCleanup(@()fclose(fid));
    fprintf(fid, '%s\n', jsonencode(results, 'PrettyPrint', true));
    clear fileCleanup
    finalizeGPFAEvidence(outputDir, results.source);
end

