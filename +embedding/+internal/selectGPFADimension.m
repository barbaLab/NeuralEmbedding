function selected = selectGPFADimension(byDimension, folds)
% SELECTGPFADIMENSION Require accepted fits AND finite scores in every fold.
    eligible = byDimension.nFailed == 0 & byDimension.nFitAccepted == folds & ...
        byDimension.nScored == folds & isfinite(byDimension.meanPrimary);
    selected = NaN;
    if any(eligible)
        candidates = sortrows(byDimension(eligible, :), 'dimension');
        [~, index] = max(candidates.meanPrimary);
        selected = candidates.dimension(index);
    end
end
