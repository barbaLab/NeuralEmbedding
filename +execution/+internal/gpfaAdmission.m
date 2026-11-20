function position = gpfaAdmission(waiting, active, devices, estimates, ramBudget, maxFitsPerGPU)
% GPFAADMISSION First waiting task fitting both RAM and per-device limits.
%   Pure planner: no device queries, pool creation, random draws or mutation.
    position = [];
    available = ramBudget-sum(estimates(active));
    for j = 1:numel(waiting)
        k = waiting(j);
        if estimates(k) > available, continue; end
        if startsWith(devices(k), 'cuda:') && nnz(devices(active) == devices(k)) >= maxFitsPerGPU
            continue;
        end
        position = j;
        return;
    end
end
