function out = CrossSessionAlignment(Z_ref, Z_tgt, pars)
%CROSSSESSIONALIGNMENT Orthogonal Procrustes alignment across sessions.
%   Aligns Z_tgt to Z_ref and reports disparity, principal angles, and
%   post-alignment Pearson correlation. Works on condition-averaged or
%   raw trial embeddings provided they have matched rows.
%
%   Usage:
%       pars = diagnostics.pars.CrossSessionAlignment();
%       out  = diagnostics.CrossSessionAlignment(Z_ref, Z_tgt, pars);
%
%   Input:
%       Z_ref  - [T x d] reference session latent.
%       Z_tgt  - [T x d] target session latent (same d, matched rows).
%       pars   - struct from diagnostics.pars.CrossSessionAlignment().
%
%   Output:
%       out.Z_aligned         - Z_tgt after Procrustes.
%       out.rotation          - [d x d] orthogonal rotation matrix R.
%       out.scale             - scalar scale factor.
%       out.disparity         - Frobenius residual^2 / numel(Z_ref).
%       out.principal_angles  - [d x 1] principal angles (degrees).
%       out.mean_angle_deg    - mean principal angle.

if nargin < 3
    pars = diagnostics.pars.CrossSessionAlignment();
end

out = diagnostics.compute.crossSessionAlignment(double(Z_ref), double(Z_tgt), pars);
end
