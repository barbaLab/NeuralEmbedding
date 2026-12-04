function [model, report] = fitWithQuality(D, method, p, opts)
% FITWITHQUALITY Fit with quality gating and a fixed, prespecified refit schedule.
%   [MODEL, REPORT] = embedding.fitWithQuality(COUNTS, METHOD, FITOPTIONS)
%   fits METHOD as embedding.fit does, judges each accepted fit with
%   embedding.fitQuality, and refits on a fixed schedule when a fit is
%   rejected or flagged. MODEL carries MODEL.fitQuality and
%   MODEL.qualityRefit. REPORT.attempts lists every attempt.
%
%   OPTS (scalar struct, optional):
%     policy          name or struct for embedding.fitQualityPolicy
%                     (default "default-v1"); its refit block sets the defaults
%     maxAttempts, seedStride, allowTimescaleFloor, stopAtFirstPass
%                     override policy.refit
%     fitFunction     @(counts, method, p) -> model (default embedding.fit)
%     qualityOptions  passed to embedding.fitQuality
%
%   Schedule. Attempt 1 uses FITOPTIONS unchanged, so a fit that passes on
%   the first attempt is identical to embedding.fit. Later attempts change
%   only the seed (p.seed + k*seedStride). For GPFA_FREQUENCY with
%   allowTimescaleFloor, the second half of the budget adds a timescale floor
%   of policy.minTimescaleBins bins (gpfaBackend.minTimescaleMs) once a
%   timescale or roughness check has failed; a floored fit is a constrained
%   model and is recorded as such.
%
%   Selection. Only accepted, quality-passing attempts are eligible. Among
%   them the unconstrained class is preferred; within a class the attempt with
%   the highest training objective wins (first such attempt when
%   stopAtFirstPass). Downstream metrics, task structure and behaviour never
%   enter selection. With no passing attempt, MODEL is the accepted attempt
%   with the highest objective and MODEL.fitQuality.status remains "flag";
%   with no accepted attempt MODEL is empty. REPORT.status is "pass",
%   "passAfterRefit", "flagged" or "rejected".
%
%   Use the same OPTS for CV folds (embedding.crossValidateGPFA option
%   quality.refit) and for the full-data fit, so that CV validates the
%   procedure that produced the analysed model.
%
%   See also embedding.fitQuality, embedding.fitQualityPolicy, embedding.cvGate.
    narginchk(3, 4);
    if nargin < 4
        opts = struct();
    end
    opts = resolve(opts);
    policy = opts.policy;
    method = upper(string(method));
    base = embedding.options(p);
    useFloor = opts.allowTimescaleFloor && method == "GPFA_FREQUENCY" && policy.enabled;
    nUnconstrained = opts.maxAttempts;
    if useFloor && opts.maxAttempts > 1
        nUnconstrained = ceil(opts.maxAttempts/2);
    end
    rows = cell(opts.maxAttempts, 1);
    models = cell(opts.maxAttempts, 1);
    timescaleFailure = false;
    for k = 1:opts.maxAttempts
        q = base;
        q.seed = base.seed+(k-1)*opts.seedStride;
        floored = useFloor && k > nUnconstrained && timescaleFailure;
        if floored
            q.gpfaBackend.minTimescaleMs = policy.minTimescaleBins*q.binWidthMs;
        end
        [models{k}, rows{k}] = attempt(D, method, q, k, floored, policy, opts);
        if rows{k}.qualityStatus == "flag"
            reasons = models{k}.fitQuality.reasons;
            timescaleFailure = timescaleFailure || any(ismember(reasons, ...
                ["timescaleBelowFloor", "latentRoughness"]));
        end
        if opts.stopAtFirstPass && rows{k}.qualityStatus == "pass"
            rows = rows(1:k);
            models = models(1:k);
            break;
        end
    end
    attempts = vertcat(rows{:});
    [selected, status] = choose(attempts, policy);
    model = [];
    if ~isnan(selected)
        model = models{selected};
    end
    report = struct('schemaVersion', 1, 'method', method, 'policy', policy, ...
        'attempts', attempts, 'selectedAttempt', selected, 'status', status, ...
        'rule', "accepted and quality-passing; unconstrained class first; highest training objective", ...
        'createdUTC', string(datetime('now', 'TimeZone', 'UTC')));
    if ~isempty(model)
        model.qualityRefit = rmfield(report, 'policy');
    end
end

function opts = resolve(opts)
% resolve Merge options with the policy's refit defaults.
    assert(isstruct(opts) && isscalar(opts), 'embedding:FitWithQuality', 'Options must be a scalar struct.');
    known = {'policy', 'maxAttempts', 'seedStride', 'allowTimescaleFloor', 'stopAtFirstPass', ...
        'fitFunction', 'qualityOptions'};
    unknown = setdiff(fieldnames(opts), known);
    assert(isempty(unknown), 'embedding:FitWithQuality', 'Unknown options: %s', strjoin(unknown, ', '));
    if ~isfield(opts, 'policy') || isempty(opts.policy)
        opts.policy = embedding.fitQualityPolicy();
    elseif ~isstruct(opts.policy) || ~isfield(opts.policy, 'refit')
        opts.policy = embedding.fitQualityPolicy(opts.policy);
    end
    for f = ["maxAttempts", "seedStride", "allowTimescaleFloor", "stopAtFirstPass"]
        if ~isfield(opts, f) || isempty(opts.(f))
            opts.(f) = opts.policy.refit.(f);
        end
    end
    if ~opts.policy.enabled
        opts.maxAttempts = 1;
    end
    if ~isfield(opts, 'fitFunction') || isempty(opts.fitFunction)
        opts.fitFunction = @(counts, m, q)embedding.fit(counts, m, q);
    end
    if ~isfield(opts, 'qualityOptions') || isempty(opts.qualityOptions)
        opts.qualityOptions = struct();
    end
    validateattributes(opts.maxAttempts, {'numeric'}, {'scalar', 'integer', 'positive'});
    validateattributes(opts.seedStride, {'numeric'}, {'scalar', 'integer', 'positive'});
end

function [model, row] = attempt(D, method, q, k, floored, policy, opts)
% attempt One seeded fit, its acceptance and its quality; failures are kept.
    model = [];
    accepted = false;
    status = "rejected";
    reason = "";
    reasons = "";
    objective = NaN;
    iterations = NaN;
    started = tic;
    try
        model = opts.fitFunction(D, char(method), q);
        acceptance = embedding.fitAcceptance(model);
        accepted = acceptance.accepted;
        reason = string(acceptance.reason);
        objective = trainingObjective(model);
        if isfield(model, 'fitDiagnostics') && isfield(model.fitDiagnostics, 'iterations')
            iterations = double(model.fitDiagnostics.iterations);
        end
        if accepted
            model.fitQuality = embedding.fitQuality(model, D, policy, opts.qualityOptions);
            status = model.fitQuality.status;
            reasons = strjoin(model.fitQuality.reasons, ";");
        end
    catch ex
        reason = "fit_error:" + string(ex.message);
        model = [];
    end
    row = table(k, q.seed, floored, accepted, status, reason, string(reasons), objective, ...
        iterations, toc(started), 'VariableNames', {'attempt', 'seed', 'timescaleFloor', ...
        'accepted', 'qualityStatus', 'acceptanceReason', 'qualityReasons', 'objective', ...
        'iterations', 'seconds'});
end

function [selected, status] = choose(attempts, policy)
% choose Apply the prespecified selection rule.
    selected = NaN;
    passing = attempts.accepted & (attempts.qualityStatus == "pass" | ...
        (~policy.enabled & attempts.qualityStatus == "notAssessed"));
    if any(passing)
        for floored = [false true]
            pool = find(passing & attempts.timescaleFloor == floored);
            if ~isempty(pool)
                selected = best(attempts, pool);
                break;
            end
        end
        status = "pass";
        if selected > 1
            status = "passAfterRefit";
        end
        return;
    end
    accepted = find(attempts.accepted);
    if isempty(accepted)
        status = "rejected";
        return;
    end
    unconstrained = accepted(~attempts.timescaleFloor(accepted));
    if isempty(unconstrained)
        unconstrained = accepted;
    end
    selected = best(attempts, unconstrained);
    status = "flagged";
end

function index = best(attempts, pool)
% best Highest finite training objective; the earliest attempt breaks ties.
    values = attempts.objective(pool);
    values(~isfinite(values)) = -Inf;
    [~, k] = max(values);
    index = pool(k);
end

function value = trainingObjective(model)
% trainingObjective Final training objective, comparable within one backend.
    value = NaN;
    if isfield(model, 'fitDiagnostics') && isfield(model.fitDiagnostics, 'objective') && ...
            ~isempty(model.fitDiagnostics.objective)
        value = double(model.fitDiagnostics.objective(end));
    elseif isfield(model, 'logLikelihood') && ~isempty(model.logLikelihood)
        value = double(model.logLikelihood(end));
    end
end
