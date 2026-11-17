function [cleanup, info] = frequencyPath()
% FREQUENCYPATH Scope the verified native frequency dependency's MATLAB path.
    root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    dep = fullfile(root, 'external', 'fast-mdlag', 'mDLAG');
    info = embedding.internal.frequencyDependency();
    oldPath = path;
    cleanup = onCleanup(@()path(oldPath));
    addpath(fullfile(dep, 'core_mdlag'), fullfile(dep, 'util'), ...
        fullfile(dep, 'variable_transformations'), '-begin');
    required = ["em_mdlag_freq", "init_mdlag", "inferX_freq", "freq2time_mdlag", "fftseq"];
    for name = required
        selected = which(char(name));
        assert(startsWith(string(selected), string(dep)+filesep), ...
            'embedding:Dependency', 'A conflicting %s shadows the pinned fast-mDLAG source.', name);
    end
    % The verified frequency call graph never calls invChol_mex; only the
    % separate upstream time-domain inferX does. Do not load/probe its binary.
    info.mexBinaryPresent = isfile(fullfile(dep, 'util', 'invChol', ['invChol_mex.' mexext]));
    info.mexAvailable = info.mexBinaryPresent;
    info.mexUsed = false;
    info.mexUsage = 'not used: pinned frequency fitting and inference have no invChol_mex calls';
end

