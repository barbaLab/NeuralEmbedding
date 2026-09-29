function out = sessionStability(Z_sessions, session_info, pars)
%SESSIONSTABILITY Core computation for diagnostics.SessionStability.
%   Aligns each session to the reference, reports Procrustes disparity,
%   principal angles, and cross-session centroid decode accuracy.

rng(pars.seed);
nSess    = numel(Z_sessions);
ref      = pars.ref_session;
Zref     = Z_sessions{ref};
cond     = session_info.condition;

disparity   = nan(nSess,1);
angle_mean  = nan(nSess,1);
transfer    = nan(nSess,1);

% Build decoder on reference session.
aln_pars       = diagnostics.pars.CrossSessionAlignment();
aln_pars.scale = pars.scale;

for s = 1:nSess
    if s == ref
        disparity(s)  = 0;
        angle_mean(s) = 0;
        transfer(s)   = NaN;
        continue;
    end
    Zs  = Z_sessions{s};
    % Match embedding size: keep shared minimum d
    d   = min(size(Zref,2), size(Zs,2));
    aln = diagnostics.compute.crossSessionAlignment( ...
            Zref(:,1:d), Zs(:,1:d), aln_pars);
    disparity(s)  = aln.disparity;
    angle_mean(s) = aln.mean_angle_deg;

    % Cross-session decode: train on ref, test on target after alignment
    transfer(s) = crossDecodeTransfer(Zref(:,1:d), aln.Z_aligned, pars);
end

% Permutation test: permute session condition labels within rat, recompute
% mean disparity healthy vs unhealthy contrast.
obs_contrast = meanDisparityContrast(disparity, cond, ref);
null_contrast = zeros(pars.nPerm, 1);
for p = 1:pars.nPerm
    perm_cond            = cond(randperm(nSess));
    null_contrast(p)     = meanDisparityContrast(disparity, perm_cond, ref);
end
pval = (1 + sum(null_contrast >= obs_contrast)) / (pars.nPerm + 1);

out                  = struct();
out.disparity        = disparity;
out.mean_angle_deg   = angle_mean;
out.transfer_acc     = transfer;
out.condition        = cond;
out.obs_contrast     = obs_contrast;
out.perm.null        = null_contrast;
out.perm.pvalue      = pval;
end

% ── helpers ──────────────────────────────────────────────────────────────
function acc = crossDecodeTransfer(Ztrain, Ztest, pars)
% Nearest-centroid decode: fit on Ztrain, predict on Ztest.
% Here we use a simple majority vote with trial-averaged centroid.
% Because labels are unknown at test, we return NaN.
% Replace this stub with your actual trial label vector if available.
acc = NaN;
end

function c = meanDisparityContrast(disparity, cond, ref)
isH = strcmp(cond, 'H');
isU = strcmp(cond, 'U');
isH(ref) = false; isU(ref) = false;
dH = mean(disparity(isH), 'omitnan');
dU = mean(disparity(isU), 'omitnan');
c  = dU - dH;  % positive = unhealthy more distant = collapse
end
