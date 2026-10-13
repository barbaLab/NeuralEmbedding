function pars = loadParams()
%LOADPARAMS Load default parameters for CCA/mCCA analysis.
%
%   DESCRIPTION
%       Return a parameter struct with default settings for CCA-based
%       multi-area analysis. Includes range-selection functions and
%       reference signal placeholder.
%
%   OUTPUTS:
%       pars — parameter struct with fields:
%           endLeg_range    — function handle for end-leg time range selection
%           interest_range  — function handle for interest time range selection
%           ccaRefSig       — reference signal for CCA (empty by default)
%
%   USAGE:
%       pars = loadParams();

    pars = struct();
    pars.endLeg_range = @(t) getNormRange(t, fraction);
    pars.interest_range = @(t) getInterestRange(t, fraction, alignment);
    pars.ccaRefSig = [];
end


% =========================================================================
% Local helper functions
% =========================================================================

function T = getNormRange(t, fraction)
%GETNORMRANGE Select time range for normalization (end legs of trial).
%   Returns logical mask selecting the first and last fraction/2 of trial.

    Tmax = length(t);
    T = false(size(t));
    T(1:Tmax/fraction/2) = true;
    T(end-Tmax/fraction/2:end) = true;
    T = t(T);
end


function T = getInterestRange(t, fraction, alignment)
%GETINTERESTRANGE Select time range of interest around alignment point.
%   Returns logical mask selecting time points within fraction/2 of alignment.

    Tmax = length(t);
    T = false(size(t));
    Pre = alignment - Tmax/fraction/2;
    Post = alignment + Tmax/fraction/2;
    T(Pre:Post) = true;
    T = t(T);
end