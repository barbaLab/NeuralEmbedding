function quality = fitQuality(model, D, policy, opts)
% FITQUALITY Identification and pathology diagnostics for one fitted model.
%   QUALITY = embedding.fitQuality(MODEL, COUNTS) judges MODEL against the
%   training COUNTS it was fitted on, under embedding.fitQualityPolicy().
%   QUALITY = embedding.fitQuality(MODEL, COUNTS, POLICY, OPTS) uses a named
%   or struct POLICY. OPTS (scalar struct, optional):
%     latentFunction  @(model, counts) -> cell of native latents (rank x bins);
%                     defaults to embedding.infer(...).nativeLatent
%     keepExamples    number of training trials whose native latents are
%                     stored for plotting (default 3)
%
%   embedding.fitAcceptance answers whether the optimizer finished correctly.
%   This function answers whether the result is a usable description: it does
%   not refit and it never reads task events, outcomes, phases or behaviour.
%
%   Checks (one row each in QUALITY.checks; GP-only checks are not applicable
%   to FA; PCA is not assessed because it has no noise model):
%     Q1 timescaleBelowFloor   GP timescale < minTimescaleBins bins
%     Q1 timescaleBeyondWindow GP timescale > maxTimescaleWindowFraction of
%                              the shortest training trial
%     Q2 latentRoughness       mean squared bin difference / (2 variance) of
%                              each inferred native training latent; about 0
%                              for smooth paths, about 1 for white noise
%     Q3 loadingParticipation  participation ratio of squared native loadings
%     Q3 loadingTopShare       largest single-unit share of a loading column
%     Q4 privateVarianceFloor  fraction of units at the private-variance floor
%     Q5 latentShare           shared-variance share of each native latent
%     Q8 trialSupport, unitSupport
%   Q6 (seed stability) and Q9 (agreement with CV fold models) need other
%   models; see embedding.fitWithQuality and embedding.cvGate.
%
%   QUALITY.status is "pass" (every applicable check passed), "flag" (at least
%   one failed) or "notAssessed" (policy disabled, fit not accepted, or method
%   without a noise model). QUALITY.reasons lists failed check names.
%
%   See also embedding.fitQualityPolicy, embedding.fitAcceptance,
%   reporting.plotFitQuality.
    narginchk(2, 4);
    if nargin < 3 || isempty(policy)
        policy = embedding.fitQualityPolicy();
    elseif ~isstruct(policy) || ~isfield(policy, 'refit')
        policy = embedding.fitQualityPolicy(policy);
    end
    if nargin < 4
        opts = struct();
    end
    opts = defaults(opts);
    quality = emptyRecord(policy);
    if ~policy.enabled
        quality.reasons = "policy_disabled";
        return;
    end
    assert(isstruct(model) && isscalar(model) && isfield(model, 'method'), ...
        'embedding:FitQuality', 'Pass one fitted model.');
    quality.method = upper(string(model.method));
    acceptance = embedding.fitAcceptance(model);
    if ~acceptance.accepted
        quality.reasons = "fit_not_accepted:" + string(acceptance.reason);
        return;
    end
    % PPCA's isotropic noise is a summary of the discarded spectrum, not a
    % per-unit noise model, so the FA/GPFA checks do not apply to PCA.
    if quality.method == "PCA" || ~isfield(model, 'params') || ~isfield(model.params, 'C') || ...
            ~isfield(model.params, 'R') || isempty(model.params.R)
        quality.reasons = "method_without_noise_model";
        return;
    end
    D = datareader.trials(D);
    isGP = startsWith(quality.method, "GPFA");
    C = double(model.params.C);
    R = double(model.params.R);
    if ~isvector(R)
        R = diag(R);
    end
    R = R(:);
    [nUnits, rank] = size(C);
    binMs = double(model.options.binWidthMs);
    lengths = cellfun(@(x)size(x, 2), D(:));
    quality.applicable = true;
    quality.support = struct('nTrials', numel(D), 'nUnits', nUnits, 'rank', rank, ...
        'nBins', sum(lengths), 'shortestTrialBins', min(lengths), 'binWidthMs', binMs);
    quality.dataHash = string(performance.hash(D));

    % Q4: private variances at the floor set from the training variance.
    Y = embedding.transform(D, model, false);
    allY = cat(2, Y{:});
    variance = var(allY, 0, 2);
    floorValue = model.options.minVarFraction*variance;
    atFloor = R <= floorValue*(1+1e-3)+eps;
    quality.units = table(string(model.unitIds(:)), R, floorValue, R./max(floorValue, eps), atFloor, ...
        'VariableNames', {'unitId', 'privateVariance', 'floor', 'ratioToFloor', 'atFloor'});

    % Q3 and Q5: native loading columns, in the standardized fitting space.
    squared = C.^2;
    participation = sum(squared, 1).^2./max(sum(squared.^2, 1), eps);
    topShare = max(squared, [], 1)./max(sum(squared, 1), eps);
    total = sum(squared, 'all')+sum(R);
    share = sum(squared, 1)/total;

    % Q1: timescales per native latent; NaN when the backend reports none.
    tau = nan(1, rank);
    if isGP
        tau = timescales(model, rank, binMs);
    end
    windowMs = min(lengths)*binMs;

    % Q2: empirical roughness of inferred native training latents.
    roughness = nan(1, rank);
    implied = nan(1, rank);
    examples = {};
    orthVariance = nan(1, rank);
    if isGP
        native = opts.latentFunction(model, D);
        assert(iscell(native) && numel(native) == numel(D), 'embedding:FitQuality', ...
            'The latent function must return one native latent per trial.');
        X = cat(2, native{:});
        assert(size(X, 1) == rank, 'embedding:FitQuality', 'Native latents do not match the model rank.');
        steps = cellfun(@(x)diff(x, 1, 2), native(:), 'UniformOutput', false);
        dX = cat(2, steps{:});
        roughness = mean(dX.^2, 2)'./max(2*var(X, 0, 2)', eps);
        implied = 1-exp(-.5*(binMs./tau).^2);
        nKeep = min(opts.keepExamples, numel(native));
        examples = native(1:nKeep);
        if isfield(model, 'orthTransform') && isequal(size(model.orthTransform), [rank rank])
            orthVariance = var(model.orthTransform*X, 0, 2)';
        end
    end
    quality.latents = table((1:rank)', tau(:), roughness(:), implied(:), participation(:), ...
        topShare(:), share(:), 'VariableNames', {'latent', 'timescaleMs', 'roughness', ...
        'impliedRoughness', 'participationUnits', 'topUnitShare', 'sharedShare'});
    quality.examples = examples;
    quality.orthOrderedByVariance = all(diff(orthVariance(isfinite(orthVariance))) <= 1e-12);
    quality.orthVariance = orthVariance;

    % Assemble the checks. A check that cannot be evaluated is not applicable,
    % never silently passed.
    rows = {
        check("Q1", "timescaleBelowFloor", min(tau), policy.minTimescaleBins*binMs, ">=", isGP && any(isfinite(tau)))
        check("Q1", "timescaleBeyondWindow", max(tau), policy.maxTimescaleWindowFraction*windowMs, "<=", isGP && any(isfinite(tau)))
        check("Q2", "latentRoughness", max(roughness), policy.maxRoughness, "<=", isGP)
        check("Q3", "loadingParticipation", min(participation), policy.minParticipationUnits, ">=", true)
        check("Q3", "loadingTopShare", max(topShare), policy.maxTopUnitShare, "<=", true)
        check("Q4", "privateVarianceFloor", mean(atFloor), policy.maxFloorUnitFraction, "<=", true)
        check("Q5", "latentShare", min(share), policy.minLatentShare, ">=", true)
        check("Q8", "trialSupport", numel(D), policy.minTrials, ">=", true)
        check("Q8", "unitSupport", nUnits/rank, policy.minUnitsPerLatent, ">=", true)
        };
    quality.checks = vertcat(rows{:});
    applicable = quality.checks.applicable;
    failed = applicable & ~quality.checks.passed;
    quality.reasons = quality.checks.name(failed);
    if any(failed)
        quality.status = "flag";
    else
        quality.status = "pass";
    end
end

function opts = defaults(opts)
% defaults Fill optional arguments.
    assert(isstruct(opts) && isscalar(opts), 'embedding:FitQuality', 'Options must be a scalar struct.');
    known = struct('latentFunction', @nativeLatents, 'keepExamples', 3);
    unknown = setdiff(fieldnames(opts), fieldnames(known));
    assert(isempty(unknown), 'embedding:FitQuality', 'Unknown fitQuality options: %s', strjoin(unknown, ', '));
    for f = string(fieldnames(known))'
        if ~isfield(opts, f)
            opts.(f) = known.(f);
        end
    end
    assert(isa(opts.latentFunction, 'function_handle'), 'embedding:FitQuality', ...
        'latentFunction must be a function handle.');
end

function native = nativeLatents(model, D)
% nativeLatents Posterior native latents of the training trials.
    native = embedding.infer(model, D).nativeLatent;
end

function tau = timescales(model, rank, binMs)
% timescales GP timescales in ms for every supported backend.
%   Classical GPFA stores gamma (unitless); the optional backends record
%   fitDiagnostics.timescaleMs when they are fitted.
    tau = nan(1, rank);
    if isfield(model, 'fitDiagnostics') && isfield(model.fitDiagnostics, 'timescaleMs') && ...
            numel(model.fitDiagnostics.timescaleMs) == rank
        tau = double(model.fitDiagnostics.timescaleMs(:)');
    elseif isfield(model.params, 'gamma') && numel(model.params.gamma) == rank
        tau = binMs./sqrt(double(model.params.gamma(:)'));
    end
end

function row = check(id, name, value, threshold, comparator, applicable)
% check One typed check row; NaN values are not applicable.
    if isempty(value) || ~isfinite(value)
        applicable = false;
        value = NaN;
    end
    passed = true;
    if applicable
        switch comparator
            case ">="
                passed = value >= threshold;
            case "<="
                passed = value <= threshold;
        end
    end
    row = table(string(id), string(name), double(value), double(threshold), ...
        string(comparator), logical(applicable), logical(passed), ...
        'VariableNames', {'id', 'name', 'value', 'threshold', 'comparator', 'applicable', 'passed'});
end

function quality = emptyRecord(policy)
% emptyRecord The record shape shared by every outcome.
    quality = struct('schemaVersion', 1, 'policy', policy, 'method', "", ...
        'applicable', false, 'status', "notAssessed", 'reasons', strings(0, 1), ...
        'checks', table(), 'latents', table(), 'units', table(), 'support', struct(), ...
        'examples', {{}}, 'orthOrderedByVariance', true, 'orthVariance', [], ...
        'dataHash', "", 'createdUTC', string(datetime('now', 'TimeZone', 'UTC')));
end
