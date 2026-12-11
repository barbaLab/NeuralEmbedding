function paths = setupNeuralEmbedding()
% SETUPNEURALEMBEDDING Add the NeuralEmbedding library and optional user-owned custom directory.
%
%   This function is safe to call from any current working directory.
%   It does not trigger downloads and does not persist path changes.
%
%   OUTPUTS:
%       paths — struct with fields:
%           root             — absolute path to the NeuralEmbedding installation
%           custom           — absolute path to the optional 'custom' directory
%           customAvailable  — logical flag indicating whether 'custom' exists
%
%   USAGE:
%       setupNeuralEmbedding

    root = fileparts(mfilename('fullpath'));
    localDir = fullfile(root, 'custom');

    addpath(root);

    % Restore only locally installed dependency entry points; no downloads.
    for folder = localPaths(root)'
        addpath(folder);
    end

    if isfolder(localDir)
        addpath(localDir);
    end

    paths = struct(...
        'root', root, ...
        'custom', localDir, ...
        'customAvailable', isfolder(localDir));
end

function folders = localPaths(root)
% localPaths Only dependency entry folders, never recursive package subfolders.
    dependencies = installation.manifest();
    folders = strings(0, 1);
    for ii = 1:height(dependencies.fileExchange)
        item = dependencies.fileExchange(ii, :);
        folder = fullfile(root, '.neuralembedding', 'matlab', item.Name, item.Subfolder);
        if isfolder(folder)
            folders(end+1, 1) = folder; %#ok<AGROW>
        end
    end
end
