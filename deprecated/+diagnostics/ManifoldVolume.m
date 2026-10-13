function out = ManifoldVolume(Z, pars)
%MANIFOLDVOLUME Estimates the occupied latent volume from trial embeddings.
%   Computes the log-determinant of the latent covariance (log-vol),
%   the PCA-volume (product of retained standard deviations), and
%   optionally a convex-hull volume (requires Statistics Toolbox).
%
%   Usage:
%       pars = diagnostics.pars.ManifoldVolume();
%       out  = diagnostics.ManifoldVolume(Z, pars);
%
%   Input:
%       Z    - [T x d] latent matrix. Rows = trials or time bins.
%       pars - struct from diagnostics.pars.ManifoldVolume().

if nargin < 2
    pars = diagnostics.pars.ManifoldVolume();
end

out = diagnostics.compute.manifoldVolume(double(Z), pars);
end
