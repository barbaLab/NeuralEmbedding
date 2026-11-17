function report = install(varargin)
% INSTALL Forward the archived entry point to the supported dependency installer.
    warning('installation:LegacyEntryPoint', 'Use installNeuralEmbedding instead of the archived install script.');
    root = fileparts(fileparts(mfilename('fullpath')));
    addpath(root);
    if nargout > 0
        report = installNeuralEmbedding(varargin{:});
    else
        installNeuralEmbedding(varargin{:});
    end
end
