function audit = outcomeAudit(registry)
% OUTCOMEAUDIT Count physical trials, rather than duplicated windows, per role.
    F = registry.folds;
    [g, audit] = findgroups(F(:, {'parent_outer_fold', 'split_level', 'fold_id', 'role'}));
    audit.nSuccess = zeros(height(audit), 1);
    audit.nFailure = zeros(height(audit), 1);
    audit.nGroups = zeros(height(audit), 1);
    for j = 1:height(audit)
        Q = F(g == j, :);
        [~, ix] = unique(Q.original_trial_id);
        audit.nSuccess(j) = sum(Q.trial_outcome(ix) == "Success");
        audit.nFailure(j) = sum(Q.trial_outcome(ix) == "Failure");
        audit.nGroups(j) = numel(unique(Q.trial_group_id));
    end
    audit.successFraction = audit.nSuccess./(audit.nSuccess+audit.nFailure);
    audit.hasBothOutcomes = audit.nSuccess > 0 & audit.nFailure > 0;
end
