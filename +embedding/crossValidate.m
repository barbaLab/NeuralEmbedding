function out = crossValidate(D, methods, dims, opts)
% CROSSVALIDATE Leakage-safe whole-trial cross-validation for every method.
%   out = embedding.crossValidate(counts, methods, dims, opts) evaluates each
%   candidate dimension of each method on held-out whole trials and selects
%   a dimension with one rule. Every fit sees training trials only, including
%   unit filtering, centring and scaling. opts is the "cv" section of
%   embedding.options; see help embedding.options for every field.
%
%   Designs (opts.design):
%     flat    the core: a dims-by-folds grid. Each fold fits on the other
%             folds and is scored on its own trials; one dimension per method
%             is selected. Run on all trials, it is the training-only
%             dimension selection of a final full-data fit.
%     nested  for each outer fold, the flat core runs on the outer training
%             trials only, the selected dimension is refitted on them and
%             the held-out outer trials are scored. Outer scores estimate
%             within-session performance of the whole procedure.
%
%   Scores (opts.score; embedding.internal.cvScores), for every method:
%     prediction  masked prediction MSE of target units from the others
%                 (embedding.predictUnits; opts.targets "each" or a fraction)
%     trialScore  held-out log likelihood per observation (embedding.scoreTrials)
%   opts.evaluation = "latentInference" infers held-out latents from all test
%   units instead; it is out-of-sample inference, not a score (flat only).
%
%   Every fold runs the same task (embedding.internal.cvTask): fit, optional
%   quality-gated refits (opts.quality.refit), fitAcceptance, fitQuality,
%   then evaluation. Failed, rejected and unscored folds stay in the output.
%
%   Selection (embedding.internal.cvSelect): best mean score among dimensions
%   whose folds were all fitted, accepted and finitely scored and, when
%   opts.quality.gate, all quality-pass; ties choose the smaller dimension.
%   Selection is within each method unless opts.compareAcrossMethods is
%   true, which also pools methods whose scores are comparable according to
%   their score metadata (exact densities of the same data, or the same loss).
%
%   OUT (identical fields and summary columns for every method and design):
%     summary            one row per fold task: method, stage ("flat",
%                        "inner" or "outer"), outerFold, fold, dimension,
%                        statuses, quality, score, mse, r2Constant, r2Event,...
%     byDimension        one row per method, outer fold (0 when flat) and
%                        candidate dimension, with fold counts and mean score
%     selection          one row per selection: outerFold, group, method,
%                        dimension, meanScore
%     methods            the evaluated methods, in input order
%     selectedDimension  flat: one per method (NaN when none); nested: NaN,
%                        each outer fold selects its own (selection)
%     folds              the fold records (embedding.internal.cvTask)
%     score, quality, options, outerFoldId, trialIds, execution
%
%   See also embedding.options, embedding.cvGate, embedding.predictUnits,
%   embedding.scoreTrials, embedding.folds, embedding.splitRegistry.
    perfScope = performance.recordStage('embedding.crossValidate');  %#ok<NASGU>
    narginchk(3, 4);
    if nargin < 4
        opts = struct();
    end
    opts = embedding.options(opts, "cv");
    D = datareader.trials(D);
    methods = unique(upper(reshape(string(methods), [], 1)), 'stable');
    [names, capabilities] = embedding.methods();
    assert(~isempty(methods) && all(ismember(methods, string(names))), 'embedding:Method', ...
        'Choose methods from embedding.methods().');
    validateattributes(dims, {'numeric'}, {'vector', 'real', 'finite', 'integer', 'positive', 'nonempty'});
    dims = unique(dims(:)');
    nTrials = numel(D);
    trialIds = opts.trialIds;
    if isempty(trialIds)
        trialIds = string((1:nTrials)');
    end
    assert(numel(trialIds) == nTrials, 'embedding:CVOptions', 'One trial ID per trial is required.');
    score = embedding.internal.cvScores(opts.score);
    [outer, nFolds, groups] = outerPartition(nTrials, trialIds, opts);

    plan = struct('D', {D}, 'methods', methods, 'dims', dims, 'trialIds', trialIds, ...
        'opts', opts, 'score', score, 'capabilities', capabilities, 'groups', groups, ...
        'preparedBytes', 0);
    runs = {};
    if opts.design == "flat"
        [tasks, plan] = gridTasks(plan, 1:nTrials, outer, "flat", 0, opts.seed);
        [records, runs{end+1}] = runTasks(tasks, opts, "flat");
        inner = records;
    else
        tasks = {};
        for f = 1:nFolds
            train = find(outer ~= f);
            [fold, ~] = innerPartition(train, f, trialIds, groups, opts);
            [t, plan] = gridTasks(plan, train, fold, "inner", f, opts.seed+100*f);
            tasks{end+1, 1} = t; %#ok<AGROW>
        end
        [inner, runs{end+1}] = runTasks(vertcat(tasks{:}), opts, "inner");
    end
    byDimension = dimensionSummary(inner, methods);
    [selection, byDimension, rule] = selectDimensions(byDimension, inner, opts, score);
    records = inner;
    if opts.design == "nested"
        [tasks, missing] = outerTasks(plan, outer, selection, nFolds);
        outerRecords = {};
        if ~isempty(tasks)
            [outerRecords, runs{end+1}] = runTasks(tasks, opts, "outer");
        end
        records = [inner; outerRecords; missing];
    end
    selected = nan(numel(methods), 1);
    if opts.design == "flat"
        for m = 1:numel(methods)
            row = selection(selection.method == methods(m), :);
            if ~isempty(row)
                selected(m) = row.dimension(1);
            end
        end
    end
    out = struct('schemaVersion', 1, 'design', opts.design, 'methods', methods, ...
        'candidateDimensions', dims, 'evaluation', opts.evaluation, ...
        'score', scoreDefinition(score, records, methods), 'outerFoldId', outer, 'nFolds', nFolds, ...
        'trialIds', trialIds, 'folds', {records}, 'summary', recordTable(records), ...
        'byDimension', byDimension, 'selection', selection, 'selectedDimension', selected, ...
        'selectionRule', rule, 'quality', opts.quality, 'options', opts, 'execution', {runs}, ...
        'provenanceStatus', "", 'registryHash', "", ...
        'scope', "Within-session whole-trial cross-validation");
    if ~isempty(opts.splitRegistry)
        out.provenanceStatus = string(opts.splitRegistry.status);
        out.registryHash = string(opts.splitRegistry.registryHash);
    end
end

function [outer, K, groups] = outerPartition(n, trialIds, opts)
% outerPartition Outer (nested) or flat fold of every trial, and its groups.
    groups = opts.groupIds;
    if ~isempty(opts.splitRegistry)
        assert(isempty(opts.outerFoldId), 'embedding:Registry', 'Use either a registry or explicit outer IDs.');
        parent = -1;
        if opts.design == "flat"
            parent = 0;  % the registry's training-only selection folds
        end
        [outer, K] = embedding.internal.registryFolds(opts.splitRegistry, trialIds, parent);
        assert(numel(outer) == n, 'embedding:RegistryKeys', 'One registry key per trial is required.');
        [~, ix] = ismember(trialIds, opts.splitRegistry.manifest.sample_id);
        groups = opts.splitRegistry.groups(ix);
    elseif isempty(opts.outerFoldId)
        K = opts.folds;
        outer = embedding.folds(n, K, opts.seed, opts.foldMode, groups);
    else
        K = opts.folds;
        outer = opts.outerFoldId(:);
        assert(numel(outer) == n && all(ismember(outer, 1:K)) && numel(unique(outer)) == K, ...
            'embedding:Folds', 'Invalid outer fold IDs.');
    end
    if isempty(groups)
        groups = (1:n)';
    end
    assert(numel(groups) == n, 'embedding:Groups', 'One group ID per trial is required.');
    groups = string(groups(:));
    for g = unique(groups)'
        assert(isscalar(unique(outer(groups == g))), 'embedding:Folds', 'Dependent trials cross outer folds.');
    end
end

function [fold, K] = innerPartition(train, f, trialIds, groups, opts)
% innerPartition Inner folds of outer fold F, built from its training trials only.
    if isempty(opts.splitRegistry)
        K = opts.innerFolds;
        fold = embedding.folds(numel(train), K, opts.seed+100*f, opts.foldMode, groups(train));
    else
        [fold, K] = embedding.internal.registryFolds(opts.splitRegistry, trialIds(train), f);
    end
end

function [tasks, plan] = gridTasks(plan, trainSet, fold, stage, outerFold, seedBase)
% gridTasks One task per method, candidate dimension and fold of TRAINSET.
%   Fold g fits on trainSet(fold ~= g) with seed seedBase+g and is scored on
%   trainSet(fold == g). Seeds are shared by every method and dimension.
    K = max(fold);
    tasks = cell(numel(plan.methods), numel(plan.dims), K);
    for m = 1:numel(plan.methods)
        base = fitOptions(plan, plan.methods(m));
        for g = 1:K
            trainIdx = trainSet(fold ~= g);
            [prepared, plan] = preparation(plan, plan.methods(m), base, trainIdx, outerFold, g);
            for k = 1:numel(plan.dims)
                p = base;
                p.dimension = plan.dims(k);
                p.seed = seedBase+g;
                tasks{m, k, g} = task(plan, plan.methods(m), p, stage, outerFold, g, trainIdx, ...
                    trainSet(fold == g), prepared, plan.opts.keepModels);
            end
        end
    end
    tasks = vertcat(tasks{:});
end

function [tasks, missing] = outerTasks(plan, outer, selection, K)
% outerTasks Refit each outer fold's selection on its training trials and score it.
    tasks = {};
    missing = {};
    for f = 1:K
        for m = 1:numel(plan.methods)
            method = plan.methods(m);
            row = selection(selection.outerFold == f & selection.method == method, :);
            p = fitOptions(plan, method);
            if isempty(row)
                chosen = selection.group(selection.outerFold == f);
                if ~any(arrayfun(@(g)any(split(g, "+") == method), chosen))
                    t = task(plan, method, p, "outer", f, f, find(outer ~= f), find(outer == f), [], true);
                    r = embedding.internal.cvTask(t, struct('identifier', 'embedding:CVFailed', ...
                        'message', 'No candidate dimension was eligible in every inner fold.'));
                    r.dimension = NaN;
                    missing{end+1, 1} = r; %#ok<AGROW>
                end
                continue
            end
            p.dimension = row.dimension(1);
            p.seed = plan.opts.seed+100*f;
            tasks{end+1, 1} = task(plan, method, p, "outer", f, f, find(outer ~= f), ...
                find(outer == f), [], true); %#ok<AGROW>
        end
    end
    tasks = vertcat(tasks{:});
end

function t = task(plan, method, p, stage, outerFold, fold, trainIdx, testIdx, prepared, keepModel)
% task One execution.runGPFATasks value task for embedding.internal.cvTask.
    o = plan.opts;
    settings = struct('score', o.score, 'evaluation', o.evaluation, 'targets', o.targets, ...
        'inference', o.inference, 'keepLatents', o.keepLatents, 'keepModel', keepModel, ...
        'quality', o.quality, 'performance', o.performance);
    t = struct('id', sprintf('%s-%s-%d-%d-d%d', method, stage, outerFold, fold, p.dimension), ...
        'kind', 'fold', 'method', method, 'counts', {plan.D}, 'fitOptions', p, ...
        'parameters', struct('stage', stage, 'outerFold', outerFold, 'fold', fold, ...
        'trainIdx', trainIdx(:), 'testIdx', testIdx(:), 'trialIds', plan.trialIds, ...
        'settings', settings, 'prepared', {prepared}));
end

function p = fitOptions(plan, method)
% fitOptions Shared fit options with the score's and the method's requirements.
    p = plan.opts.fitOptions;
    if plan.opts.evaluation == "score"
        for f = string(fieldnames(plan.score.requirements))'
            p.(f) = plan.score.requirements.(f);
        end
    end
    if ~plan.capabilities.presmoothing(plan.capabilities.method == method)
        p.smoothWidthMs = 0;
    end
end

function [prepared, plan] = preparation(plan, method, p, trainIdx, outerFold, fold)
% preparation Training-only fold cache shared by every dimension, within a byte budget.
    prepared = [];
    backends = plan.opts.performance;
    if ~backends.PreparedFolds || plan.preparedBytes > backends.MaxPreparedBytes
        return
    end
    try
        prepared = embedding.internal.prepareFold(plan.D(trainIdx), method, p, ...
            struct('validationFold', [outerFold fold], 'trainingIndices', trainIdx(:), ...
            'trainingGroups', plan.groups(trainIdx)));
        plan.preparedBytes = plan.preparedBytes+prepared.retainedBytes;
        if plan.preparedBytes > backends.MaxPreparedBytes
            prepared = [];
        end
    catch ex
        prepared = struct('PreparationError', ex.message, 'Identifier', ex.identifier);
    end
end

function [records, run] = runTasks(tasks, opts, wave)
% runTasks Run fold tasks on one scheduling layer; keep failures as records.
%   Each wave checkpoints in its own subfolder of CheckpointDirectory.
    executionOptions = opts.execution;
    if strlength(string(executionOptions.CheckpointDirectory)) > 0
        executionOptions.CheckpointDirectory = fullfile(executionOptions.CheckpointDirectory, char(wave));
    end
    run = execution.runGPFATasks(tasks, executionOptions);
    records = cell(numel(tasks), 1);
    for k = 1:numel(tasks)
        record = run.records{k};
        if isempty(record)
            records{k} = embedding.internal.cvTask(tasks(k), ...
                struct('identifier', 'execution:GPFANotRun', 'message', 'Task was not run.'));
        elseif isempty(record.value)
            records{k} = embedding.internal.cvTask(tasks(k), record.error);
        else
            records{k} = record.value;
        end
    end
    run.records = {};  % the fold records are kept once, in out.folds
    run.execution = rmfield(run.execution, 'wallSeconds');  % keep the result deterministic
end

function T = recordTable(records)
% recordTable One summary row per fold record; identical columns for every method.
    rows = cell(numel(records), 1);
    for k = 1:numel(records)
        r = records{k};
        rows{k} = table(r.method, r.stage, r.outerFold, r.fold, r.dimension, r.seed, r.fitStatus, ...
            r.inferenceStatus, r.fitConverged, r.fitAccepted, r.qualityStatus, string(r.qualityReasons), ...
            r.scoreName, r.score, r.mse, r.r2Constant, r.r2Event, r.nUnits, r.logDensity, ...
            string(r.errorIdentifier), string(r.error), ...
            'VariableNames', {'method', 'stage', 'outerFold', 'fold', 'dimension', 'seed', 'fitStatus', ...
            'inferenceStatus', 'fitConverged', 'fitAccepted', 'qualityStatus', 'qualityReasons', ...
            'scoreName', 'score', 'mse', 'r2Constant', 'r2Event', 'nUnits', 'logDensity', ...
            'errorIdentifier', 'error'});  % timings stay in the fold records
    end
    T = vertcat(rows{:});
end

function T = dimensionSummary(records, methods)
% dimensionSummary One row per method, outer fold and dimension; failures stay visible.
    S = recordTable(records);
    keys = unique(S(:, {'method', 'outerFold', 'dimension'}), 'rows');
    [~, order] = sortrows([arrayfun(@(m)find(methods == m), keys.method), keys.outerFold, keys.dimension]);
    keys = keys(order, :);
    n = height(keys);
    [nFolds, nFailed, nScored, nConverged, nAccepted, nPass, nFlag, nEligible] = deal(zeros(n, 1));
    [meanScore, sdScore] = deal(nan(n, 1));
    for k = 1:n
        rows = S(S.method == keys.method(k) & S.outerFold == keys.outerFold(k) & ...
            S.dimension == keys.dimension(k), :);
        ok = rows.fitStatus == "ok" & rows.inferenceStatus == "ok" & rows.fitAccepted;
        nFolds(k) = height(rows);
        nFailed(k) = nnz(~ok);
        nConverged(k) = nnz(rows.fitConverged);
        nAccepted(k) = nnz(rows.fitAccepted);
        nPass(k) = nnz(rows.fitAccepted & rows.qualityStatus == "pass");
        nFlag(k) = nnz(rows.fitAccepted & rows.qualityStatus == "flag");
        nEligible(k) = nnz(rows.fitAccepted & ismember(rows.qualityStatus, ["pass", "notApplicable"]));
        finite = ok & isfinite(rows.score);
        nScored(k) = nnz(finite);
        if any(finite)
            meanScore(k) = mean(rows.score(finite));
            sdScore(k) = std(rows.score(finite));
        end
    end
    T = [keys, table(nFolds, nFailed, nScored, nConverged, nAccepted, nPass, nFlag, nEligible, ...
        meanScore, sdScore, false(n, 1), 'VariableNames', {'nFolds', 'nFailed', 'nScored', ...
        'nFitConverged', 'nFitAccepted', 'nQualityPass', 'nQualityFlag', 'nQualityEligible', ...
        'meanScore', 'sdScore', 'selected'})];
end

function [selection, byDimension, rule] = selectDimensions(byDimension, records, opts, score)
% selectDimensions Apply the one selection rule to every outer fold and group.
    selection = table(zeros(0, 1), strings(0, 1), strings(0, 1), zeros(0, 1), zeros(0, 1), ...
        'VariableNames', {'outerFold', 'group', 'method', 'dimension', 'meanScore'});
    if opts.evaluation ~= "score" || ~score.selectable
        rule = "none: " + opts.evaluation + " is not a selectable score";
        return
    end
    comparable = comparableMethods(records, score);
    rule = "";
    for f = unique(byDimension.outerFold)'
        methods = unique(byDimension.method(byDimension.outerFold == f), 'stable');
        groups = num2cell(methods);
        if opts.compareAcrossMethods && nnz(ismember(methods, comparable)) > 1
            pooled = methods(ismember(methods, comparable));
            groups = [{pooled}; num2cell(methods(~ismember(methods, comparable)))];
        end
        for g = 1:numel(groups)
            rows = find(byDimension.outerFold == f & ismember(byDimension.method, groups{g}));
            [index, rule] = embedding.internal.cvSelect(byDimension(rows, :), score.direction, opts.quality.gate);
            if index == 0
                continue
            end
            row = rows(index);
            byDimension.selected(row) = true;
            selection(end+1, :) = {f, strjoin(groups{g}, "+"), byDimension.method(row), ...
                byDimension.dimension(row), byDimension.meanScore(row)}; %#ok<AGROW>
        end
    end
    if strlength(rule) == 0
        [~, rule] = embedding.internal.cvSelect(byDimension([], :), score.direction, opts.quality.gate);
    end
end

function methods = comparableMethods(records, score)
% comparableMethods Methods whose every scored fold says the score is comparable.
    scored = strings(0, 1);
    ok = false(0, 1);
    for k = 1:numel(records)
        r = records{k};
        if r.inferenceStatus ~= "ok" || isempty(fieldnames(r.scoreDetail))
            continue
        end
        scored(end+1, 1) = r.method; %#ok<AGROW>
        ok(end+1, 1) = score.comparable(r.scoreDetail); %#ok<AGROW>
    end
    candidates = unique(scored, 'stable');
    methods = candidates(arrayfun(@(m)all(ok(scored == m)), candidates));
end

function definition = scoreDefinition(score, records, methods)
% scoreDefinition The score row and each method's backend score semantics.
    rows = cell(numel(methods), 1);
    for m = 1:numel(methods)
        name = "";
        exact = false;
        bound = false;
        comparable = false;
        backend = "";
        for k = 1:numel(records)
            r = records{k};
            if r.method == methods(m) && r.inferenceStatus == "ok" && ~isempty(fieldnames(r.scoreDetail))
                name = r.scoreName;
                comparable = score.comparable(r.scoreDetail);
                if isfield(r.scoreDetail, 'isExactLikelihood')
                    exact = r.scoreDetail.isExactLikelihood;
                    bound = r.scoreDetail.isVariationalBound;
                    backend = string(r.scoreDetail.backendDefinition);
                end
                break
            end
        end
        rows{m} = table(methods(m), name, exact, bound, comparable, backend, 'VariableNames', ...
            {'method', 'scoreName', 'isExactLikelihood', 'isVariationalBound', 'comparable', ...
            'backendDefinition'});
    end
    definition = struct('name', score.name, 'primary', score.primary, 'direction', score.direction, ...
        'requirements', score.requirements, 'byMethod', vertcat(rows{:}));
end
