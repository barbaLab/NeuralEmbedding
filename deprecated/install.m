function install()
%INSTALL Initialize NeuralEmbedding dependencies (mCCA, UMAP).
%
%   This script performs one-time setup of optional embedding backends
%   that are not shipped with the core library:
%
%       1. Clones the mCCA repository (lcparra/mcca) into +embedding/+CCA/+mcca
%       2. Extracts and registers the UMAP implementation from umapAndEpp.zip
%
%   Each dependency is installed only once (checked via existsnotempty).
%
%   NOTE: tSNEfolder is defined for future use but is not currently installed.
%
%   USAGE:
%       install

    paths = setupNeuralEmbedding();
    rootFolder = paths.root;

    CCAfolder   = fullfile(rootFolder, '+embedding', '+CCA', '+mcca');
    UMAPfolder  = fullfile(rootFolder, '+embedding', '+UMAP', 'umapAndEpp');
    tSNEfolder  = fullfile(rootFolder, '+embedding', '+tSNE');

    % --- mCCA (Multi-set Canonical Correlation Analysis) ---
    if ~existsnotempty(CCAfolder)
        msetCCAgit = 'https://github.com/lcparra/mcca.git';
        gitclone(msetCCAgit, CCAfolder);
    end

    % --- UMAP (Uniform Manifold Approximation and Projection) ---
    if ~existsnotempty(UMAPfolder)
        UMAProot  = fullfile(rootFolder, '+embedding', '+UMAP');
        zipfile   = [UMAPfolder, '.zip'];
        unzip(zipfile, UMAPfolder);
        addpath(genpath(UMAPfolder));
    end
end


% ---------------------------------------------------------------------------
% Local helper functions
% ---------------------------------------------------------------------------

function value = existsnotempty(folderPath)
%EXISTSNOTEMPTY Check whether a folder exists and contains more than the
%   standard '.' and '..' entries.

    value = logical(exist(folderPath, 'dir'));
    value = value && (numel(dir(folderPath)) > 2);
end