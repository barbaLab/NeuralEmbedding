function [E, ProjMatrix, ProjMatrixInv, Corr] = MCCA(Dall, pars)
%MCCA Multi-set Canonical Correlation Analysis across datasets.
%
%   DESCRIPTION
%       Align multiple datasets (e.g., from different recording areas or
%       sessions) into a shared latent space using Multi-set CCA. Each
%       dataset is randomly subsampled to the minimum trial count before
%       projection.
%
%   INPUTS:
%       Dall  — cell array of datasets, one per set
%       pars  — parameter struct with fields per dataset:
%           nTrial  — number of trials in each dataset
%           TrialL  — trial length vector for each dataset
%
%   OUTPUTS:
%       E            — cell array of coregistered (projected) data per set
%       ProjMatrix   — cell array of projection matrices per set
%       ProjMatrixInv — cell array of pseudo-inverses of projection matrices
%       Corr         — inter-set canonical correlations
%
%   USAGE:
%       [E, ProjMatrix, ProjMatrixInv, Corr] = MCCA(Dall, pars);

    nSets       = numel(Dall);
    minTrials   = min(cellfun(@(x) size(x, 1), Dall));

    % --- Random trial subsampling ---
    randIdx = arrayfun(@(idx) randi(pars(idx).nTrial, 1, minTrials), ...
        1:nSets, 'UniformOutput', false);
    Dall_ = cellfun(@(d, idx) d(idx), Dall, randIdx, ...
        'UniformOutput', false);
    TrialL = arrayfun(@(p, idx) [p.TrialL{idx{1}}], pars, randIdx, ...
        'UniformOutput', false);

    % --- Reduce ---
    [ProjMatrix, Corr] = embedding.MCCA.reduce(Dall_, pars);
    ProjMatrixInv = cellfun(@(w) pinv(w), ProjMatrix, 'UniformOutput', false);

    % --- Project back to original trial structure ---
    E_ = cellfun(@(d, c) c * cat(2, d{:}), Dall, ProjMatrix, 'UniformOutput', false);

    E = Dall;
    for ii = 1:nSets
        index = 0;
        for jj = 1:pars(ii).nTrial
            E{ii}{jj} = E_{ii}(:, index + (1:pars(ii).TrialL{jj}), :);
            index = index + pars(ii).TrialL{jj};
        end
    end
end