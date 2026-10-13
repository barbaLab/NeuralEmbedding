function [C, Corr] = reduce(D_all, pars)
%REDUCE Internal mCCA reduction function.
%
%   DESCRIPTION
%       Agglomerate all data sets and perform mCCA. Returns component
%       vectors and inter-set correlations.
%
%   INPUTS:
%       D_all — cell array of data sets
%       pars  — parameter struct
%   OUTPUTS:
%       C    — cell array of component vectors, one per set
%       Corr — inter-set correlations
%
%   USAGE:
%       [C, Corr] = reduce(D_all, pars);

    nSets = length(D_all);

    % Agglomerate all the sets, and perform mCCA
    data = cellfun(@(eall) cat(2, eall{:}), D_all, 'UniformOutput', false);
    d = cellfun(@(x) size(x, 1), data);
    [~, Corr, C] = embedding.CCA.mcca(cat(1, data{:})', d);
end