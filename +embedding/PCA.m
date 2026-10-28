function [E, model, result] = PCA(D, p)
% PCA Fit Principal Component Analysis to binned count trials.
%
%   DESCRIPTION
%       Convenience wrapper around embedding.fit for PCA.
%       For inferring new trials, prefer embedding.infer directly.
%
%   INPUTS:
%       D   — cell array of count trials (nUnits x nBins)
%       p   — (optional) parameter struct; defaults used if omitted
%
%   OUTPUTS:
%       E       — latent (principal component) representation per trial
%       model   — fitted model object
%       result  — struct containing latent, fitDiagnostics, and metadata
%
%   USAGE:
%       [E, model, result] = PCA(D, p);

    if nargin < 2
        p = struct();
    end
    [model, result] = embedding.fit(D, 'PCA', p);
    E = result.latent;
end
