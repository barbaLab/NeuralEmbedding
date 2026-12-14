function out = taskReliability(view, registry, options)
% TASKRELIABILITY Cross-fitted observation-space task organization.
%   OUT = metrics.taskReliability(V,R,OPTIONS) uses raw count trial cells
%   (units x bins), an audited ensemble view, and its shared split registry.
%   No latent model, evaluation-target fitting, smoothing or class balancing
%   is involved. All means, unit filtering and scaling use training only.
%
%   event_template_gain = 1 - pooled test SSE(template)/SSE(constant).
%   crossfit_task_signal_energy = mean of products of separately time-
%   centered templates from independent TRAINING group halves. Negative
%   estimates are retained. Normalization is explicit per active unit/bin.
%   task_trajectory_repeatability = mean held-out trial/template temporal
%   cosine; target norms define this shape statistic, not a predictive R2.
%
%   NATURAL_ATTEMPTED keeps all eligible trials. WITHIN_SUCCESS/FAILURE fit
%   condition-only templates when supported. BYOUTCOME also summarizes the
%   same natural-population predictions without refitting. Missing support
%   gives NA/reasons; the other populations are retained. Minima are exposed
%   feasibility rules, not proof of inferential adequacy.
%
%   OUT.byArea has per-fold active units and gains per area; OUT.unitCounts
%   the native units of the view per area (variables area, n).
%
%   See also embedding.splitRegistry, metrics.ensembleControl.
    if nargin < 3
        options = struct();
    end
    options = defaults(options);
    D = datareader.trials(view.counts);
    T = datareader.trialManifest(view.manifest);
    U = datareader.unitManifest(view.unitManifest);
    keys = string(view.trialKeys(:));
    [ok, ix] = ismember(keys, T.sample_id);
    assert(all(ok) && numel(unique(keys)) == numel(keys) && numel(keys) == numel(D), ...
        'metrics:TrialKeys', 'Each count tensor needs one unique manifest sample.');
    T = T(ix, :);
    assert(all(T.selected_for_neural) && all(T.trial_outcome ~= "NoAttempt"), ...
        'metrics:Population', 'Only declared eligible grasp-aligned trials can be scored.');
    assert(height(U) == size(D{1}, 1) && all(cellfun(@(x)size(x, 2) == numel(view.time), D)), ...
        'metrics:ObservationShape', 'Counts, units and observation bins disagree.');
    assert(string(view.comparisonPopulation) ~= "MAXIMAL_COVERAGE" || string(view.ensembleView) ~= "JOINT", ...
        'metrics:Population', 'Joint comparisons require common trial populations.');
    [fold, K] = embedding.internal.registryFolds(registry, keys);
    [~, ri] = ismember(keys, registry.manifest.sample_id);
    for f = ["animal_id", "session_id", "phase", "original_trial_id", "trial_group_id", "trial_outcome", ...
        "identity_verified", "overlap_verified", "sync_verified", "chronology_verified"]
        assert(isequal(T.(f), registry.manifest.(f)(ri)), ...
            'metrics:RegistryMetadata', 'The view metadata differ from the shared split population: %s.', f);
    end
    gate = datareader.auditProvenance(T, U);
    which = "neural_cv";
    if string(view.ensembleView) == "JOINT"
        which = "joint";
    end
    status = gate.provenance_status(gate.analysis == which);
    assert(status ~= "blocked" && (status == "validated" || options.AllowProvisional), ...
        'metrics:Provenance', 'Affected measurements require verified provenance or an explicit provisional diagnostic.');
    if isfield(view, 'analysisNormalization')
        assert(strcmp(options.Normalization, 'none') || strcmp(options.Normalization, view.analysisNormalization), ...
            'metrics:Normalization', 'Control and requested normalization conflict.');
        options.Normalization = view.analysisNormalization;
    end
    % Keep units, time bins, and trials on separate axes throughout scoring.
    X = cat(3, D{:});
    if strcmp(options.Transform, 'sqrt')
        X = sqrt(X);
    end
    populations = ["NATURAL_ATTEMPTED", "WITHIN_SUCCESS", "WITHIN_FAILURE"];
    foldRows = {};
    trialRows = {};
    timeRows = {};
    unitRows = {};
    halfRows = {};
    for p = 1:numel(populations)
        mask = true(height(T), 1);
        if p > 1
            names = ["Success", "Failure"];
            mask = T.trial_outcome == names(p-1);
        end
        for f = 1:K
            train = find(fold ~= f & mask);
            test = find(fold == f & mask);
            groupTrain = registryGroups(registry, keys(train));
            groupTest = registryGroups(registry, keys(test));
            row = baseRow(T, U, view, populations(p), f, options, status, registry.registryHash);
            row.n_train = numel(train);
            row.n_test = numel(test);
            row.n_train_groups = numel(unique(groupTrain));
            row.n_test_groups = numel(unique(groupTest));
            row.n_train_success = sum(T.trial_outcome(train) == "Success");
            row.n_train_failure = sum(T.trial_outcome(train) == "Failure");
            row.n_test_success = sum(T.trial_outcome(test) == "Success");
            row.n_test_failure = sum(T.trial_outcome(test) == "Failure");
            row.train_p_success = ratio(row.n_train_success, numel(train));
            row.test_p_success = ratio(row.n_test_success, numel(test));
            row.n_trial_groups = row.n_test_groups;
            row.n_trials = row.n_test;
            row.n_physical_trials = numel(unique(T.original_trial_id(test)));
            row.n_success = row.n_test_success;
            row.n_failure = row.n_test_failure;
            row.p_success = row.test_p_success;
            row.condition_diversity = numel(unique(T.trial_outcome(train))) > 1;
            row.task_sse = NaN;
            row.constant_sse = NaN;
            row.signal_energy = NaN;
            row.repeatability = NaN;
            row.n_units_scored = 0;
            if row.n_train_groups < options.MinTrainGroups || row.n_test_groups < options.MinTestGroups
                row.eligibility_status = "unsupported";
                row.reason = "INSUFFICIENT_INDEPENDENT_GROUPS";
                if p > 1
                    row.reason = "UNSUPPORTED_CONDITION";
                end
                foldRows{end+1} = struct2table(row); continue;  %#ok<AGROW>
            end
            [Y, active, scale, offset, variance] = preprocess(X, train, U, options);
            row.n_units_scored = sum(active);
            if ~any(active)
                row.eligibility_status = "unsupported";
                row.reason = "NO_TRAINING_VARIABLE_UNITS";
                foldRows{end+1} = struct2table(row); continue;  %#ok<AGROW>
            end
            if string(view.ensembleView) == "JOINT" && ~all(ismember(unique(U.area), U.area(active)))
                row.eligibility_status = "unsupported";
                row.reason = "JOINT_AREA_WITHOUT_TRAINING_VARIABLE_UNITS";
                foldRows{end+1} = struct2table(row); continue;  %#ok<AGROW>
            end
            % Learn both references from training trials; evaluate their errors on test trials.
            meanTask = mean(Y(:, :, train), 3);
            constant = mean(meanTask, 2);
            E = (Y(:, :, test)-meanTask).^2;
            B = (Y(:, :, test)-constant).^2;
            row.task_sse = sum(E, 'all');
            row.constant_sse = sum(B, 'all');
            row.denominator_threshold = options.DenominatorTolerance*max(1, sum(Y(:, :, test).^2, 'all'));
            if row.constant_sse <= row.denominator_threshold
                row.eligibility_status = "unsupported";
                row.reason = "ZERO_OR_NEAR_ZERO_BASELINE";
            end
            centered = meanTask-mean(meanTask, 2);
            shape = nan(numel(test), 1);
            for j = 1:numel(test)
                z = Y(:, :, test(j));
                z = z-mean(z, 2);
                normProduct = norm(z, 'fro')*norm(centered, 'fro');
                if normProduct > options.DenominatorTolerance
                    shape(j) = sum(z.*centered, 'all')/normProduct;
                end
            end
            row.repeatability = mean(shape, 'omitnan');
            % Half assignment is keyed, outcome-aware and restricted to training.
            H = T(train, :);
            halfOpts = struct('OuterFolds', 2, 'InnerFolds', 2, 'Seed', options.Seed+f, ...
                'MinTrainGroups', options.MinHalfGroups, 'MinTestGroups', options.MinHalfGroups, ...
                'AllowProvisional', options.AllowProvisional);
            halves = embedding.splitRegistry(H, halfOpts);
            if halves.outerFolds == 2
                [h, ~] = embedding.internal.registryFolds(halves, H.sample_id);
                A = mean(Y(:, :, train(h == 1)), 3);
                C = mean(Y(:, :, train(h == 2)), 3);
                % Each half uses the same prescribed temporal-centering operator.
                % No pooled noisy reference is subtracted from both halves.
                A = A-mean(A, 2);
                C = C-mean(C, 2);
                row.signal_energy = mean(A.*C, 'all');
                htab = H(:, {'sample_id', 'original_trial_id', 'trial_group_id', 'trial_outcome'});
                htab.half = h;
                htab.fold_id = repmat(f, height(H), 1);
                htab.population_id = repmat(populations(p), height(H), 1);
                halfRows{end+1} = htab;  %#ok<AGROW>
            else
                row.signal_reason = "INSUFFICIENT_INDEPENDENT_TRAINING_HALVES";
            end
            % Marginal contributions avoid a trial x time x unit CSV explosion.
            tr = T(test, {'animal_id', 'session_id', 'phase', 'sample_id', 'original_trial_id', ...
                'trial_group_id', 'trial_outcome'});
            tr.task_sse = reshape(sum(E, [1 2]), [], 1);
            tr.constant_sse = reshape(sum(B, [1 2]), [], 1);
            tr.repeatability = shape;
            tr.fold_id = repmat(f, numel(test), 1);
            tr.population_id = repmat(populations(p), numel(test), 1);
            trialRows{end+1} = tr;  %#ok<AGROW>
            tt = table(view.time(:), reshape(sum(E, [1 3]), [], 1), reshape(sum(B, [1 3]), [], 1), ...
                repmat(f, numel(view.time), 1), repmat(populations(p), numel(view.time), 1), ...
                'VariableNames', {'time_seconds', 'task_sse', 'constant_sse', 'fold_id', 'population_id'});
            timeRows{end+1} = tt;  %#ok<AGROW>
            ut = U(:, {'unit_id', 'compound_unit_id', 'area', 'source_row', 'longitudinal_unit_id'});
            ut.retained = active;
            ut.training_variance = variance;
            ut.training_offset = offset;
            ut.training_weight = scale;
            ut.task_sse = nan(height(U), 1);
            ut.constant_sse = nan(height(U), 1);
            ut.task_sse(active) = reshape(sum(E, [2 3]), [], 1);
            ut.constant_sse(active) = reshape(sum(B, [2 3]), [], 1);
            ut.fold_id = repmat(f, height(U), 1);
            ut.population_id = repmat(populations(p), height(U), 1);
            unitRows{end+1} = ut; foldRows{end+1} = struct2table(row);  %#ok<AGROW>
        end
    end
    out = struct('schemaVersion', 1, 'definitionVersion', "1.0.0", 'options', options, ...
        'status', status, 'valid', status == "validated", 'byFold', concat(foldRows), ...
        'byTrial', concat(trialRows), 'byTime', concat(timeRows), 'byUnit', concat(unitRows), ...
        'halves', concat(halfRows), 'session', table(), 'byOutcome', table(), 'byArea', table(), ...
        'unitCounts', unitCounts(U), ...
        'registryHash', registry.registryHash, ...
        'inputHash', performance.hash({view, registry.registryHash}, FieldOrder="asGiven"), ...
        'configHash', performance.hash(options, FieldOrder="asGiven"), ...
        'codeHash', performance.sourceRevision());
    summaries = {};
    for p = 1:numel(populations)
        z = out.byFold(out.byFold.population_id == populations(p), :);
        good = all(ismember(z.eligibility_status, ["validated", "provisional"])) && height(z) == K;
        modelSSE = sum(z.task_sse);
        baseSSE = sum(z.constant_sse);
        gain = NaN;
        if good && baseSSE > sum(z.denominator_threshold)
            gain = 1-modelSSE/baseSSE;
        end
        energy = NaN;
        if all(isfinite(z.signal_energy))
            energy = mean(z.signal_energy);
        end
        repeat = NaN;
        if ~isempty(out.byTrial)
            q = out.byTrial(out.byTrial.population_id == populations(p), :);
            if good
                repeat = mean(q.repeatability, 'omitnan');
            end
        end
        scores = [gain energy repeat];
        nums = [modelSSE energy repeat];
        dens = [baseSSE 1 1];
        for m = 1:3
            r = z(1, :);
            r.fold_id = 0;
            r.n_trials = sum(z.n_test);
            r.n_trial_groups = sum(z.n_test_groups);
            r.n_physical_trials = sum(z.n_physical_trials);
            r.n_success = sum(z.n_test_success);
            r.n_failure = sum(z.n_test_failure);
            r.p_success = ratio(r.n_success, r.n_trials);
            r.score = scores(m);
            r.numerator = nums(m);
            r.denominator = dens(m);
            metric = ["event_template_gain", "crossfit_task_signal_energy", "task_trajectory_repeatability"];
            r.metric_id = metric(m);
            r.units = "dimensionless";
            if m == 2
                r.units = string(options.Transform)+"CountSquaredPerUnitBin";
            end
            r.aggregation = "pooled_heldout_SSE_ratio";
            if m == 2
                r.aggregation = "equal_outer_fold_mean_of_training_half_products";
            end
            if m == 3
                r.aggregation = "equal_heldout_trial_mean_temporal_cosine";
            end
            if ~isfinite(r.score)
                r.eligibility_status = "unsupported";
                r.reason = join(unique(z.reason(strlength(z.reason) > 0)), ";");
                if strlength(r.reason) == 0
                    r.reason = "UNSUPPORTED_METRIC";
                end
            end
            summaries{end+1} = r;  %#ok<AGROW>
        end
    end
    out.session = vertcat(summaries{:});
    % Outcome summaries reuse natural predictions and their training templates.
    if ~isempty(out.byTrial)
        natural = out.byTrial(out.byTrial.population_id == "NATURAL_ATTEMPTED", :);
        rows = {};
        for condition = ["Success", "Failure"]
            z = natural(natural.trial_outcome == condition, :);
            a = sum(z.task_sse);
            b = sum(z.constant_sse);
            score = NaN;
            reason = "UNSUPPORTED_CONDITION";
            if ~isempty(z) && b > options.DenominatorTolerance
                score = 1-a/b;
                reason = "";
            end
            rows{end+1} = table(condition, height(z), a, b, score, reason, ...
                'VariableNames', {'condition', 'n_test', 'task_sse', 'constant_sse', 'score', 'reason'});  %#ok<AGROW>
        end
        out.byOutcome = vertcat(rows{:});
    end
    if ~isempty(out.byUnit)
        rows = {};
        for pop = populations
            for f = 1:K
                z = out.byUnit(out.byUnit.population_id == pop & out.byUnit.fold_id == f, :);
                total = sum(z.training_variance(z.retained));
                weightedTotal = sum(z.training_variance(z.retained).*z.training_weight(z.retained).^2);
                for area = unique(U.area)'
                    a = z(z.area == area, :);
                    numer = sum(a.task_sse, 'omitnan');
                    denom = sum(a.constant_sse, 'omitnan');
                    weighted = sum(a.training_variance(a.retained).*a.training_weight(a.retained).^2);
                    gain = NaN;
                    if denom > options.DenominatorTolerance
                        gain = 1-numer/denom;
                    end
                    rows{end+1} = table(pop, f, area, sum(a.retained), sum(a.training_variance(a.retained)), ...
                        ratio(sum(a.training_variance(a.retained)), total), weighted, ratio(weighted, weightedTotal), numer, denom, gain, ...
                        'VariableNames', {'population_id', 'fold_id', 'area', 'n_active_units', 'training_variance', ...
                        'native_variance_fraction', 'weighted_training_variance', 'weighted_variance_fraction', ...
                        'task_sse', 'constant_sse', 'event_template_gain'});  %#ok<AGROW>
                end
            end
        end
        out.byArea = vertcat(rows{:});
    end
    out.valid = status == "validated" && all(isfinite(out.session.score(out.session.population_id == "NATURAL_ATTEMPTED")));
end
function o = defaults(o)
    d = struct('Transform', 'sqrt', 'Normalization', 'none', 'Seed', 1, ...
        'MinTrainGroups', 2, 'MinTestGroups', 1, 'MinHalfGroups', 1, ...
        'DenominatorTolerance', 1e-12, 'AllowProvisional', false);
    assert(isempty(setdiff(fieldnames(o), fieldnames(d))), 'metrics:TaskOptions', ...
        'Unknown task reliability option.');
    for f = string(fieldnames(d))'
        if ~isfield(o, f)
            o.(f) = d.(f);
        end
    end
    o.Transform = validatestring(o.Transform, {'none', 'sqrt'});
    o.Normalization = validatestring(o.Normalization, {'none', 'trainingUnitSD', 'trainingAreaRMS'});
    for f = ["MinTrainGroups", "MinTestGroups", "MinHalfGroups"]
        validateattributes(o.(f), {'numeric'}, {'scalar', 'integer', 'positive'});
    end
    validateattributes(o.DenominatorTolerance, {'numeric'}, {'scalar', 'finite', 'positive'});
    validateattributes(o.Seed, {'numeric'}, {'scalar', 'integer', 'nonnegative', '<=', 2^32-1});
end
function [Y, active, scale, offset, variance] = preprocess(X, train, U, o)
    flat = reshape(X(:, :, train), size(X, 1), []);
    variance = var(flat, 1, 2);
    offset = mean(flat, 2);
    % Repeated sqrt(integer) values can have a tiny positive computed variance
    % after summation. Detect exact constants before any inverse scale is used.
    variable = max(flat, [], 2) > min(flat, [], 2);
    variance(~variable) = 0;
    active = U.qc_valid & variable & variance > 0;
    scale = ones(size(variance));
    if strcmp(o.Normalization, 'trainingUnitSD')
        scale(active) = 1./sqrt(variance(active));
    elseif strcmp(o.Normalization, 'trainingAreaRMS')
        for area = unique(U.area)'
            ix = active & U.area == area;
            if any(ix)
                scale(ix) = 1/sqrt(sum(variance(ix)));
            end
        end
    end
    scale(~active) = 0;
    Y = (X(active, :, :)-offset(active)).*scale(active);
end
function row = baseRow(T, U, V, pop, f, o, status, splitHash)
    condition = "All";
    if pop == "WITHIN_SUCCESS"
        condition = "Success";
    elseif pop == "WITHIN_FAILURE"
        condition = "Failure";
    end
    row = struct('animal_id', T.animal_id(1), 'session_id', T.session_id(1), 'phase', T.phase(1), ...
        'metric_definition_version', "1.0.0", 'inferential_role', "descriptive_validation", ...
        'population_id', pop, 'ensemble_view', string(V.ensembleView), 'model_method', "OBSERVATION_SPACE", ...
        'fit_reference', "outer_training_only", 'fold_id', f, 'condition', condition, ...
        'normalization', string(o.Normalization), 'transform', string(o.Transform), 'seed', o.Seed, ...
        'source_population', string(V.comparisonPopulation), 'weighting_rule', "natural_observed_trials", ...
        'convergence_status', "not_applicable_closed_form", 'eligibility_status', status, 'reason', "", ...
        'signal_reason', "", 'baseline_id', "training_constant", 'target_type', "event_template", ...
        'prediction_horizon', "contemporaneous_event_locked", ...
        'denominator_threshold', NaN, 'split_hash', splitHash);
end
function t = unitCounts(U)
% unitCounts Native units of the view per area (variables area, n).
    [area, ~, ix] = unique(U.area);
    t = table(area, accumarray(ix, 1), 'VariableNames', {'area', 'n'});
end
function g = registryGroups(r, keys)
    [ok, ix] = ismember(keys, r.manifest.sample_id);
    assert(all(ok), 'metrics:TrialKeys', 'Unmapped trial key.');
    g = r.groups(ix);
end
function out = concat(rows)
    out = table();
    if ~isempty(rows)
        out = vertcat(rows{:});
    end
end
function v = ratio(a, b)
    v = NaN;
    if b > 0
        v = a/b;
    end
end
