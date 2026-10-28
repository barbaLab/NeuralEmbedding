function bytes = estimateMemory(session, cfg)
% ESTIMATEMEMORY Conservative working estimate, not an observed memory peak.
% Includes 12 latent-time dense workspaces, copies and process overhead.
    n = size(session.counts{1}, 1);
    T = max(cellfun(@(x)size(x, 2), session.counts));
    d = max(cfg.dimensions);
    bins = sum(cellfun(@(x)size(x, 2), session.counts));
    bytes = 2*1024^3+8*(12*(d*T)^2+8*n*bins+4*n^2);
end
