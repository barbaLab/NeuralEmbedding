function [D, time] = binSpikes(spikes, alignmentTimes, window, binWidthMs)
%BINSPIKES Bin spike timestamps into aligned count trials.
%
%   DESCRIPTION
%       Bins raw spike timestamps into a cell array of count matrices,
%       one per trial, keeping one row per supplied unit (including units
%       with zero spikes).
%
%   INPUTS:
%       spikes          — cell array of spike timestamp vectors (one per unit)
%       alignmentTimes  — vector of alignment times (one per trial)
%       window          — 1x2 vector [tStart, tEnd] defining the binning window
%       binWidthMs      — scalar bin width in milliseconds (must be positive)
%
%   OUTPUTS:
%       D               — cell array of count matrices (nUnits x nBins) per trial
%       time            — vector of bin centre times (in seconds, relative to alignment)
%
%   DETAILS
%       - The window is divided into an integer number of equal-width bins.
%       - Spike timestamps outside the window are discarded.
%       - Each output row corresponds to one unit; units with no spikes
%         contribute a row of zeros.
%
%   USAGE:
%       [D, time] = binSpikes(spikes, alignmentTimes, window, binWidthMs);

    % --- Input validation ---
    validateattributes(alignmentTimes, {'numeric'}, {'vector', 'real', 'finite', 'nonempty'});
    validateattributes(window,         {'numeric'}, {'vector', 'numel', 2, 'real', 'finite'});
    validateattributes(binWidthMs,     {'numeric'}, {'scalar', 'finite', 'positive'});

    % --- Compute bin edges and centres ---
    step       = binWidthMs / 1000;          % bin width in seconds
    nb         = diff(window) / step;
    assert(nb >= 2 && abs(nb - round(nb)) < 1e-8, ...
        'embedding:Window', 'Window must contain an integer number of bins.');
    edges = window(1) + (0:round(nb)) * step;
    time  = edges(1:end-1) + step / 2;       % bin centres

    % --- Bin spikes for each trial ---
    D = cell(numel(alignmentTimes), 1);
    for t = 1:numel(D)
        D{t} = zeros(numel(spikes), numel(time));
        for u = 1:numel(spikes)
            ts = double(spikes{u}(:));
            assert(all(isfinite(ts)), 'embedding:Spikes', 'Spike timestamps must be finite.');
            rel = ts - alignmentTimes(t);
            rel = rel(rel >= window(1) & rel < window(2));
            D{t}(u, :) = histcounts(rel, edges);
        end
    end
end
