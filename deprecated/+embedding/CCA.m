function [E, ProjMatrix, VarExplained] = CCA(D, pars)
%CCA Cross-Canonical Correlation Analysis across recording areas.
%
%   DESCRIPTION
%       Project multi-area trial data into a shared canonical subspace
%       using CCA (two areas) or mCCA (multi-set extension).
%
%   INPUTS:
%       D       — cell array of trial data, grouped by recording area
%       pars    — parameter struct (see +CCA/loadParams.m for defaults)
%
%   OUTPUTS:
%       E               — cell array of reduced (projected) data per area
%       ProjMatrix      — cell array of projection matrices per area
%       VarExplained    — cell array of explained variance per area
%
%   USAGE:
%       [E, ProjMatrix, VarExplained] = CCA(D, pars);

    % --- Reshape trial data into sample-by-dimension matrices ---
    D_ = arrayfun(@(aidx) cat(2, D{:, aidx})', ...
        1:size(D, 2), 'UniformOutput', false);

    % --- Delegate to the CCA reduction routine ---
    [E, ProjMatrix, VarExplained{1}] = embedding.CCA.reduce(D_, pars);
end