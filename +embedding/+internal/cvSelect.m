function [index, rule] = cvSelect(candidates, direction, gate)
% CVSELECT The one dimension-selection rule of embedding.crossValidate.
%   [index, rule] = embedding.internal.cvSelect(candidates, direction, gate)
%   returns the row of CANDIDATES (a byDimension table of one selection
%   group) with the best mean score, or 0 when none is eligible. A row is
%   eligible when every fold fitted, was accepted and was scored with a
%   finite value, and, when GATE is true, every fold passed fit quality or
%   has no applicable quality checks (nQualityEligible). DIRECTION ("min" or
%   "max") comes from the score table. Ties go to the smaller dimension, then
%   to the earlier row.
%
%   See also embedding.crossValidate, embedding.internal.cvScores.
    eligible = candidates.nFailed == 0 & candidates.nFitAccepted == candidates.nFolds & ...
        candidates.nScored == candidates.nFolds & isfinite(candidates.meanScore);
    if gate
        eligible = eligible & candidates.nQualityEligible == candidates.nFolds;
    end
    value = candidates.meanScore;
    if direction == "min"
        value = -value;
    else
        assert(direction == "max", 'embedding:CVScore', 'direction must be "min" or "max".');
    end
    value(~eligible) = -Inf;
    index = 0;
    rows = find(eligible);
    if ~isempty(rows)
        best = rows(value(rows) == max(value(rows)));
        [~, k] = min(candidates.dimension(best));
        index = best(k);
    end
    rule = "best mean " + direction + " score; every fold fitted, accepted and finite";
    if gate
        rule = rule + "; every fold passes fit quality";
    end
    rule = rule + "; ties choose the smaller dimension";
end
