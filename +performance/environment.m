function e = environment()
% ENVIRONMENT Recorded runtime and resource facts; unknown values stay explicit.
%   e = performance.environment() captures MATLAB/toolbox/BLAS versions,
%   CPU/RAM availability, current process-pool size, thread policy and source
%   digests. It separately probes reference Toeplitz dispatch and whether the
%   qualified MEX binary loads; a present binary need not be the active path.
%   Process-lifetime peak working set is labeled. Per-job/worker peak RAM is
%   not inferred from it. Unavailable physical-core/GPU facts remain unknown.
    e = struct('schemaVersion', 1, 'matlabVersion', version, 'release', version('-release'), ...
        'computer', computer, 'toolboxes', ver, 'cpu', getenv('PROCESSOR_IDENTIFIER'), ...
        'logicalCores', NaN, 'physicalCores', NaN, 'matlabComputeCores', NaN, 'ramBytes', NaN, 'availableRAMBytes', NaN, ...
        'poolType', 'none', 'workerCount', 0, 'maxNumCompThreads', NaN, 'blas', 'not measured', ...
        'gpu', 'not measured', 'workerPeakRAM', 'not measured', 'processLifetimePeakBytes', NaN);
    try
        if ispc
            count = str2double(getenv('NUMBER_OF_PROCESSORS'));
        elseif ismac
            [status, output] = system('sysctl -n hw.logicalcpu');
            assert(status == 0);
            count = str2double(strtrim(output));
        else
            [status, output] = system('getconf _NPROCESSORS_ONLN');
            assert(status == 0);
            count = str2double(strtrim(output));
        end
        if isscalar(count) && isfinite(count) && count > 0 && count == fix(count)
            e.logicalCores = count;
        end
    catch
    end
    try
        e.matlabComputeCores = feature('numcores');
    catch
    end
    try
        e.maxNumCompThreads = maxNumCompThreads;
    catch
    end
    try
        e.blas = version('-blas');
    catch
    end
    try
        [~, s] = memory;
        e.ramBytes = s.PhysicalMemory.Total;
        e.availableRAMBytes = s.PhysicalMemory.Available;
    catch
    end
    try
        p = gcp('nocreate');
        if ~isempty(p)
            e.poolType = class(p);
            e.workerCount = p.NumWorkers;
        end
    catch
    end
    if ispc
        try
            process = System.Diagnostics.Process.GetCurrentProcess();
            process.Refresh();
            e.processLifetimePeakBytes = double(process.PeakWorkingSet64);
        catch
        end
    end
    e.mex = struct('qualifiedPath', which('embedding.GPFA.util.invToeplitz.invToeplitzFastZohar'), ...
        'unqualifiedWrapperPath', which('invToeplitzFast'), ...
        'compiledFunctionResolved', false, 'activeBackend', 'not probed');
    e.mex.compiledFunctionResolved = endsWith(e.mex.qualifiedPath, ['.' mexext]);
    try
        [~, ~, probe] = embedding.GPFA.util.invToeplitz.invToeplitz(toeplitz([1 .7 .49]));
        e.mex.activeBackend = probe.resolvedMode;
        e.mex.referenceDispatch = probe;
    catch ex
        e.mex.referenceProbeError = ex.message;
    end
    try
        embedding.GPFA.util.invToeplitz.invToeplitz(toeplitz([1 .7 .49]), 2);
        e.mex.qualifiedBinaryLoads = true;
    catch ex
        e.mex.qualifiedBinaryLoads = false;
        e.mex.loaderError = ex.message;
    end
    if ispc
        try
            key = Microsoft.Win32.Registry.LocalMachine.OpenSubKey('HARDWARE\DESCRIPTION\System\CentralProcessor\0');
            e.cpu = char(key.GetValue('ProcessorNameString'));
            key.Close();
        catch
        end
    end
    e.sourceManifest = performance.sourceManifest();
    e.sourceManifestHash = performance.hash(e.sourceManifest);
end
