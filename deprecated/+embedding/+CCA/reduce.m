function [E, C, Corr] = reduce(D, pars)
%REDUCE Internal CCA reduction function.
%
%   DESCRIPTION
%       Agglomerate all conditions and perform CCA or mCCA depending on
%       the number of areas. Returns projected data, component vectors,
%       and inter-set correlations.
%
%   INPUTS:
%       D   — cell array of trial data, grouped by area
%       pars — parameter struct with fields:
%           nArea    — number of areas
%           nTrial   — number of trials per area
%           TrialL   — trial length vector
%           numPC    — number of principal components
%   OUTPUTS:
%       E     — cell array of projected data, one per area
%       C     — cell array of component vectors, one per area
%       Corr  — inter-set correlations
%
%   USAGE:
%       [E, C, Corr] = reduce(D, pars);

    % Agglomerate all of the conditions, and perform mCCA
    E_ = cell(1, pars.nArea);
    C = cell(size(D));
    Corr = cell(size(D));

    if length(D) < 2 && ~iscell(D)
        error('Input must be a cell-array of at least two elements with data from two distinct areas.');
    end

    dims = pars.numPC;

    newD = D;
    if pars.nArea == 2
        [A, B, Corr, E_{1}, E_{2}] = canoncorr(D{:});
        C = {A(:, 1:dims), B(:, 1:dims)};
    else
        data = arrayfun(@(Aidx) cat(2, D{:, Aidx}), 1:size(D, 2), 'UniformOutput', false);
        d = cellfun(@(x) size(x, 1), D);
        [~, Corr, C] = embedding.CCA.mcca(cat(1, data{:})', d);
        E_ = cellfun(@(d, c) c * d, data, C, 'UniformOutput', false);
    end

    % For each condition, store the reduced version of each data vector
    E = cell(pars.nTrial, pars.nArea);
    for jj = 1:pars.nArea
        index = 0;
        for ii = 1:pars.nTrial
            E{ii, jj} = E_{jj}(index + (1:pars.TrialL{ii}), 1:dims)';
            index = index + pars.TrialL{ii};
        end
    end
end