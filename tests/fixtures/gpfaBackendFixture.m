function [D, latent, p] = gpfaBackendFixture(nUnits, nTrials, nBins, dimension)
% GPFABACKENDFIXTURE High-SNR count fixture with known smooth latent processes.
%   Gaussian observation noise is rounded to integer counts for the NE API.
%   Large positive offset prevents clipping; no fixture unit is discarded.
    if nargin == 0
        nUnits = 18;
        nTrials = 5;
        nBins = 100;
        dimension = 3;
    end
    stream = RandStream('mt19937ar', 'Seed', 1429);
    t = (0:nBins-1)*.02;
    K = exp(-.5*((t-t')/.12).^2)+1e-6*eye(nBins);
    L = chol(K, 'lower');
    C = 4*randn(stream, nUnits, dimension);
    D = cell(nTrials, 1);
    latent = cell(nTrials, 1);
    for ii = 1:nTrials
        latent{ii} = randn(stream, dimension, nBins)*L';
        D{ii} = round(100+C*latent{ii}+.5*randn(stream, nUnits, nBins));
        assert(all(D{ii} >= 0, 'all'), 'fixture:Counts', 'Fixture offset is insufficient.');
    end
    p = embedding.options(struct('dimension', dimension, 'transform', 'none', ...
        'maxIterations', 100, 'tolerance', 1e-4, 'seed', 17));
end

