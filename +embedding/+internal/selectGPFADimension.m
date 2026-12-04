function selected = selectGPFADimension(byDimension, folds, requireQuality)
% SELECTGPFADIMENSION Require accepted fits AND finite scores in every fold.
%   With REQUIRE QUALITY (default false), every fold must also pass
%   embedding.fitQuality (byDimension.nQualityPass == folds).
    if nargin < 3
        requireQuality = false;
    end
    eligible = byDimension.nFailed == 0 & byDimension.nFitAccepted == folds & ...
        byDimension.nScored == folds & isfinite(byDimension.meanPrimary);
    if requireQuality
        assert(ismember('nQualityPass', byDimension.Properties.VariableNames), ...
            'embedding:CVQuality', 'Quality gating needs per-fold quality counts.');
        eligible = eligible & byDimension.nQualityPass == folds;
    end
    selected = NaN;
    if any(eligible)
        candidates = sortrows(byDimension(eligible, :), 'dimension');
        [~, index] = max(candidates.meanPrimary);
        selected = candidates.dimension(index);
    end
end
