function info = setupFrequencyGPFA(compileMex)
% SETUPFREQUENCYGPFA Verify sources; optionally compile upstream time-domain MEX.
%   The NE frequency backend does not use invChol_mex. Compilation is supplied
%   for the separate upstream time-domain helper and needs a C compiler.
%   One cleanup scope restores the original path, including on failure.
    if nargin == 0
        compileMex = false;
    end
    validateattributes(compileMex, {'logical'}, {'scalar'});
    [cleanup, info] = embedding.internal.frequencyPath(); %#ok<ASGLU>
    if compileMex
        root = fileparts(fileparts(mfilename('fullpath')));
        folder = fullfile(root, 'external', 'fast-mdlag', 'mDLAG', 'util', 'invChol');
        mex('-outdir', folder, fullfile(folder, 'invChol_mex.c'), ...
            ['-I' fullfile(matlabroot, 'extern', 'examples', 'refbook')], ...
            fullfile(matlabroot, 'extern', 'examples', 'refbook', 'fort.c'), ...
            '-lmwlapack', '-largeArrayDims');
        info.mexBinaryPresent = isfile(fullfile(folder, ['invChol_mex.' mexext]));
        info.mexAvailable = info.mexBinaryPresent;
    end
end

