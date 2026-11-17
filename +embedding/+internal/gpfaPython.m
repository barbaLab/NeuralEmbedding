function raw = gpfaPython(Y, p, backend, mode, state)
% GPFAPYTHON Transfer one complete fit/inference via temporary MAT files.
%   Trial lengths accompany joined arrays; no cross-trial GP is constructed.
%   Returned state contains MATLAB values only. Temporary files are removed.
    if nargin < 5
        state = struct();
    end
    bridge = embedding.internal.gpfaPythonModule();
    inputFile = [tempname '.mat'];
    outputFile = [tempname '.mat'];
    cleanup = onCleanup(@()removeFiles(inputFile, outputFile));
    state.values = cat(2, Y{:});
    state.lengths = cellfun(@(x)size(x, 2), Y);
    state.optionsJson = jsonencode(p);
    save(inputFile, '-struct', 'state', '-v7');
    try
        bridge.run_mat(inputFile, outputFile, backend, mode);
    catch ex
        error('embedding:GPFABackend', ...
            '%s GPFA %s failed. Check the dependency report, data rank and device. %s', ...
            backend, mode, ex.message);
    end
    raw = load(outputFile);
    if isfield(raw, 'diagnosticsJson')
        raw.diagnostics = jsondecode(raw.diagnosticsJson);
        raw = rmfield(raw, 'diagnosticsJson');
    end
end

function removeFiles(varargin)
    for ii = 1:nargin
        if isfile(varargin{ii})
            delete(varargin{ii});
        end
    end
end

