function out = SessionStability(Z_sessions, session_info, pars)
%SESSIONSTABILITY Full cross-session consistency analysis for one rat.
%   Takes a cell array of per-session latent embeddings, aligns each to
%   the reference session (default: first healthy), computes disparity,
%   principal angles, and cross-session decoding transfer.
%
%   Usage:
%       pars               = diagnostics.pars.SessionStability();
%       pars.ref_session   = 1;     % index into Z_sessions
%       pars.condition     = {'H','H','H','U','U'}; % labels per session
%       out = diagnostics.SessionStability(Z_sessions, session_info, pars);
%
%   Input:
%       Z_sessions   - {nSessions x 1} cell. Each cell [T x d] latent.
%       session_info - struct with fields:
%                        .condition  - {nSessions x 1} char, 'H' or 'U'.
%                        .rat_id     - scalar rat identifier.
%       pars         - struct from diagnostics.pars.SessionStability().
%
%   Output:
%       out.disparity        - [nSessions x 1] vs reference.
%       out.mean_angle_deg   - [nSessions x 1] mean principal angle.
%       out.transfer_acc     - [nSessions x 1] cross-session decode acc.
%       out.condition        - copy of session_info.condition.
%       out.perm             - struct with permutation test results.

if nargin < 3
    pars = diagnostics.pars.SessionStability();
end

out = diagnostics.compute.sessionStability(Z_sessions, session_info, pars);
end
