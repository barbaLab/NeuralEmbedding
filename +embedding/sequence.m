function seq = sequence(Y)
%SEQUENCE Preserve trial boundaries for GPFA.
%
%   DESCRIPTION
%       Wrap per-trial data into a sequence struct required by the GPFA
%       engine. Each entry stores the trial data, its length, and a trial
%       identifier.
%
%   INPUTS:
%       Y — cell array of per-trial data matrices
%
%   OUTPUTS:
%       seq — array of structs with fields:
%           y       — trial data matrix
%           T       — number of time bins
%           trialId — trial index
%
%   USAGE:
%       seq = sequence(Y);

    seq = repmat(struct('y', [], 'T', 0, 'trialId', 0), 1, numel(Y));

    for k = 1:numel(Y)
        seq(k).y     = Y{k};
        seq(k).T     = size(Y{k}, 2);
        seq(k).trialId = k;
    end
end
