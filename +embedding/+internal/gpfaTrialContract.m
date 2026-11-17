function lengths = gpfaTrialContract(Y, method)
% GPFATRIALCONTRACT Preserve explicit lengths; never harmonize them here.
    lengths = cellfun(@(x)size(x, 2), Y);
    if any(strcmp(method, {'GPFA_MGPLVM', 'GPFA_FREQUENCY'}))
        assert(all(lengths == lengths(1)), 'embedding:UnequalTrials', ...
            '%s requires equal trial lengths; no padding or truncation is performed.', method);
    end
end

