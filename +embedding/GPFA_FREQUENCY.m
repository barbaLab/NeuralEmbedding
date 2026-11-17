function [E, model, result] = GPFA_FREQUENCY(D, p)
% GPFA_FREQUENCY Fit approximate frequency-domain Bayesian GPFA to count trials.
%   D is a cell vector of units-by-bins counts; p uses embedding.options.
%   E is a cell vector of dimensions-by-bins latent trajectories.
%   See docs/how-to/gpfa-backends.md for dependencies and inference limits.
    if nargin < 2
        p = struct();
    end
    [model, result] = embedding.fit(D, 'GPFA_FREQUENCY', p);
    E = result.latent;
end

