function [gate, model] = cvGate(cv, model, opts)
% CVGATE Decide whether a full-data fit may be analysed, given its own CV.
%   [GATE, MODEL] = embedding.cvGate(CV, MODEL) checks a full-data MODEL of
%   rank r against CV = embedding.crossValidate(...) with design "flat", run
%   with the same method, fit options and quality settings on the same
%   trials. Only CV rows of MODEL's method are read; the score direction
%   comes from CV.score. MODEL is
%   returned with MODEL.cvGate = GATE, which metrics.evaluate enforces.
%   OPTS (scalar struct, optional):
%     policy               quality policy (default: CV's policy, else default-v1)
%     requireFoldQuality   true (default when policy.gateCV): every CV fold
%                          must pass quality or have no applicable checks
%
%   Cross-validation validates a procedure on fold models. The analysed
%   full-data fit is a separate optimization and is never itself validated.
%   This gate closes that gap. GATE.status:
%     "fail"  not usable: rank r absent from CV; any fold at rank r failed,
%             was rejected or was unscored; any fold failed quality (when
%             gated); the full-data fit has no passing quality record (when
%             policy.gateMetrics); or the full-data subspace disagrees with a
%             fold model (Q9: meanCos2 < policy.minFoldAgreement)
%     "flag"  usable but reported: rank r scores worse than the smallest
%             candidate rank on average across folds (rank not supported),
%             or CV selected a different rank
%     "pass"  none of the above
%   GATE.reasons lists every triggered condition.
%
%   See also embedding.crossValidate, embedding.fitQuality,
%   embedding.loadingAgreement, reporting.plotCVQuality.
    narginchk(2, 3);
    if nargin < 3
        opts = struct();
    end
    assert(isstruct(cv) && isscalar(cv) && all(isfield(cv, {'byDimension', 'summary', 'folds', 'design', 'score'})) && ...
        cv.design == "flat", 'embedding:CVGate', 'Pass the output of embedding.crossValidate with design "flat".');
    assert(isstruct(model) && isscalar(model) && isfield(model, 'options'), ...
        'embedding:CVGate', 'Pass one fitted model.');
    policy = embedding.fitQualityPolicy();
    if isfield(cv, 'quality') && isfield(cv.quality, 'policy')
        policy = cv.quality.policy;
    end
    if isfield(opts, 'policy') && ~isempty(opts.policy)
        policy = opts.policy;
        if ~isstruct(policy) || ~isfield(policy, 'refit')
            policy = embedding.fitQualityPolicy(policy);
        end
    end
    requireFoldQuality = policy.gateCV;
    if isfield(opts, 'requireFoldQuality')
        requireFoldQuality = logical(opts.requireFoldQuality);
    end
    rank = double(model.options.dimension);
    gate = struct('schemaVersion', 1, 'policy', policy, 'dimension', rank, ...
        'usable', false, 'status', "fail", 'reasons', strings(0, 1), ...
        'cvEligible', false, 'foldQualityPass', NaN, 'fullFitQuality', "notAssessed", ...
        'rankSupported', NaN, 'rankGainOverSmallest', NaN, 'selectedDimension', NaN, ...
        'scoreAtDimension', NaN, 'foldScoreSD', NaN, 'foldAgreement', table(), ...
        'foldAgreementMean', NaN, 'foldAgreementMin', NaN, ...
        'method', string(model.method), 'createdUTC', string(datetime('now', 'TimeZone', 'UTC')));
    method = string(model.method);
    selected = cv.selectedDimension(cv.methods == method);
    if ~isempty(selected)
        gate.selectedDimension = selected;
    end
    fail = strings(0, 1);
    flag = strings(0, 1);

    byDimension = cv.byDimension(cv.byDimension.method == method, :);
    summary = cv.summary(cv.summary.method == method, :);
    row = byDimension(byDimension.dimension == rank, :);
    if isempty(row)
        fail(end+1) = "dimension_not_cross_validated";
    else
        nFolds = row.nFolds;
        gate.scoreAtDimension = row.meanScore;
        gate.foldScoreSD = row.sdScore;
        gate.cvEligible = row.nFailed == 0 && row.nFitAccepted == nFolds && row.nScored == nFolds;
        if ~gate.cvEligible
            fail(end+1) = "cv_folds_failed_rejected_or_unscored";
        end
        gate.foldQualityPass = row.nQualityEligible;
        if requireFoldQuality && row.nQualityEligible < nFolds
            fail(end+1) = "cv_fold_quality_flagged";
        end
    end

    % Rank support: paired fold differences against the smallest candidate,
    % signed so that a positive gain is better in the score's direction.
    smallest = min(byDimension.dimension);
    if ~isempty(row) && rank > smallest
        a = foldScores(summary, rank);
        b = foldScores(summary, smallest);
        [folds, ia, ib] = intersect(a.fold, b.fold);
        if ~isempty(folds)
            gain = mean(a.score(ia)-b.score(ib));
            if cv.score.direction == "min"
                gain = -gain;
            end
            gate.rankGainOverSmallest = gain;
            gate.rankSupported = gain >= 0;
            if gain < 0
                flag(end+1) = "rank_scores_below_smallest_candidate";
            end
        end
    end
    if isfinite(gate.selectedDimension) && gate.selectedDimension ~= rank
        flag(end+1) = "cv_selected_rank_" + gate.selectedDimension;
    end

    % Full-data fit quality.
    if isfield(model, 'fitQuality') && isstruct(model.fitQuality) && isfield(model.fitQuality, 'status')
        gate.fullFitQuality = model.fitQuality.status;
        if gate.fullFitQuality == "notAssessed" && any(model.fitQuality.reasons == "method_without_noise_model")
            gate.fullFitQuality = "notApplicable";  % as for CV folds: no checks apply
        end
    end
    if policy.gateMetrics && ~ismember(gate.fullFitQuality, ["pass", "notApplicable"])
        fail(end+1) = "full_fit_quality_" + gate.fullFitQuality;
    end

    % Q9: agreement between the full-data subspace and every fold model.
    agreement = foldAgreement(cv, model, rank, method);
    gate.foldAgreement = agreement;
    if ~isempty(agreement) && any(isfinite(agreement.meanCos2))
        gate.foldAgreementMean = mean(agreement.meanCos2, 'omitnan');
        gate.foldAgreementMin = min(agreement.meanCos2);
        if gate.foldAgreementMin < policy.minFoldAgreement
            fail(end+1) = "full_fit_disagrees_with_fold_models";
        end
    elseif policy.enabled
        fail(end+1) = "fold_loadings_unavailable_for_agreement";
    end

    gate.reasons = [fail(:); flag(:)];
    if ~isempty(fail)
        gate.status = "fail";
    elseif ~isempty(flag)
        gate.status = "flag";
    else
        gate.status = "pass";
    end
    gate.usable = gate.status ~= "fail";
    if nargout > 1
        model.cvGate = rmfield(gate, 'policy');
        model.cvGate.policyName = string(policy.name);
        model.cvGate.policyVersion = string(policy.version);
    end
end

function T = foldScores(summary, dimension)
% foldScores Finite primary scores of accepted, scored folds at one rank.
    ok = summary.dimension == dimension & summary.fitAccepted & ...
        summary.inferenceStatus == "ok" & isfinite(summary.score);
    T = summary(ok, {'fold', 'score'});
end

function T = foldAgreement(cv, model, rank, method)
% foldAgreement Q9 rows for every fold model of the analysed rank.
    rows = {};
    for ii = 1:numel(cv.folds)
        r = cv.folds{ii};
        if r.method ~= method || r.dimension ~= rank || ~isfield(r, 'foldLoadings') || ...
                isempty(fieldnames(r.foldLoadings))
            continue;
        end
        a = embedding.loadingAgreement(model, r.foldLoadings);
        rows{end+1, 1} = table(r.fold, a.meanCos2, a.minCos2, a.nCommon, a.chance, ...
            'VariableNames', {'fold', 'meanCos2', 'minCos2', 'nCommon', 'chance'}); %#ok<AGROW>
    end
    if isempty(rows)
        T = table();
    else
        T = vertcat(rows{:});
    end
end
