function [E, model, result] = GPFA(D, p)
% GPFA Fit Gaussian Process Factor Analysis to binned count trials.
%
%   DESCRIPTION
%       Convenience wrapper around embedding.fit for GPFA.
%       For inferring new trials, prefer embedding.infer directly.
%
%   INPUTS:
%       D   — cell array of count trials (nUnits x nBins)
%       p   — (optional) parameter struct; defaults used if omitted
%
%   OUTPUTS:
%       E       — latent (factor) representation per trial
%       model   — fitted model object
%       result  — struct containing latent, fitDiagnostics, and metadata
%
%   USAGE:
%       [E, model, result] = GPFA(D, p);

    if nargin < 2
        p = struct();
    end
    [model, result] = embedding.fit(D, 'GPFA', p);
    E = result.latent;
end
