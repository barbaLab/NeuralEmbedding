function r = flowPredictability(in, p, r)
% FLOWPREDICTABILITY Score direct-horizon predictions against persistence.
%   Causal forecasting requires raw-count prefix inference; retrospective
%   transitions retain their separate interpretation.
    assert(strcmp(p.PredictionType, 'directHorizon'), 'metrics:Unsupported', ...
        'Only directHorizon models are implemented; no silent rollout substitution.');
    assert(strcmp(p.Weighting, 'equalTrial'), 'metrics:Options', 'Supported loss weighting: equalTrial.');
    p.Mode = validatestring(p.Mode, {'retrospectiveTransition', 'causalForecast'});
    causal = strcmp(p.Mode, 'causalForecast');
    if causal
        r.coordinates.causal = true;
        assert(strcmp(p.EvaluationScope, 'fullyCrossValidated') && isfield(in, 'rawCounts'), ...
            'metrics:Unsupported', 'causalForecast requires fullyCrossValidated raw-count prefix inference.');
    end
    if strcmp(p.EvaluationScope, 'fullyCrossValidated')
        r.counts.dimensions = p.Dimension;
        r.coordinates.name = 'foldFittedOrthogonalObservation';
        r.coordinates.supervision = 'unsupervised';
    end
    validateattributes(p.HorizonsSeconds, {'numeric'}, {'vector', 'finite', 'positive', 'nonempty'});
    validateattributes(p.RidgeGrid, {'numeric'}, {'vector', 'finite', 'nonnegative', 'nonempty'});
    lambda = sort(unique(p.RidgeGrid));
    [fold, manifest] = metrics.internal.foldPlan(in, p.OuterFolds, p.Seed, p.FoldMode, p.FoldID);
    H = p.HorizonsSeconds(:);
    sums = zeros(numel(H), 5);
    rows = {};
    trialRows = {};
    fitted = cell(p.OuterFolds, numel(H));
    failures = {};
    for j = 1:numel(in.trials)
        [~, ~, dt] = metrics.internal.grid(in.trials(j), p);
        bins = H/dt;
        assert(all(abs(bins-round(bins)) < 1e-8 & round(bins) >= 1), 'metrics:Options', ...
            'Every horizon must be a positive integer multiple of each trial sampling interval.');
    end
    for f = 1:p.OuterFolds
        trainIndex = find(fold ~= f);
        testIndex = find(fold == f);
        sub = metrics.internal.subset(in, trainIndex);
        try
            inner = metrics.internal.foldPlan(sub, p.InnerFolds, p.Seed+f, p.FoldMode, []);
            losses = zeros(numel(lambda), numel(H));
            for g = 1:p.InnerFolds
                [train, test] = metrics.internal.represent(sub, find(inner ~= g), find(inner == g), p, causal);
                for h = 1:numel(H)
                    a = metrics.internal.supervisedRows(train, p, 'flow', H(h));
                    b = metrics.internal.supervisedRows(test, p, 'flow', H(h));
                    for l = 1:numel(lambda)
                        m = metrics.internal.ridgeFit(a.X, a.Y, a.weight, lambda(l));
                        pred = metrics.internal.ridgePredict(m, b.X);
                        losses(l, h) = losses(l, h)+sum(b.weight.*sum((b.Y-pred).^2, 2))/sum(b.weight);
                    end
                end
            end
            [train, test, emb] = metrics.internal.represent(in, trainIndex, testIndex, p, causal);
            for h = 1:numel(H)
                [~, best] = min(losses(:, h));
                a = metrics.internal.supervisedRows(train, p, 'flow', H(h));
                b = metrics.internal.supervisedRows(test, p, 'flow', H(h));
                m = metrics.internal.ridgeFit(a.X, a.Y, a.weight, lambda(best));
                pred = metrics.internal.ridgePredict(m, b.X);
                meanY = sum(a.Y.*a.weight, 1)/sum(a.weight);
                template = taskTemplate(train, b);
                error = sum((b.Y-pred).^2, 2);
                meanError = sum((b.Y-meanY).^2, 2);
                persistence = sum((b.Y-b.X).^2, 2);
                templateError = sum((b.Y-template).^2, 2);
                total = [sum(error.*b.weight), sum(meanError.*b.weight), sum(persistence.*b.weight), ...
                    sum(templateError.*b.weight), sum(b.weight)*size(b.Y, 2)];
                sums(h, :) = sums(h, :)+total;
                rows{end+1} = table(f, H(h), lambda(best), total(1), total(2), total(3), total(4), total(5), ...
                    'VariableNames', {'Fold', 'HorizonSeconds', 'Lambda', 'SSE', 'MeanSSE', 'PersistenceSSE', 'TaskTemplateSSE', 'WeightedN'});  %#ok<AGROW>
                ids = metrics.internal.idTable(test, b.trial);
                ids.OriginSeconds = b.time;
                ids.TargetSeconds = b.targetTime;
                ids.HorizonSeconds = repmat(H(h), height(ids), 1);
                ids.Fold = repmat(f, height(ids), 1);
                ids.SquaredError = error;
                ids.PersistenceSquaredError = persistence;
                ids.Weight = b.weight;
                ids.Prediction = num2cell(pred, 2); ids.Target = num2cell(b.Y, 2); trialRows{end+1} = ids;  %#ok<AGROW>
                fitted{f, h} = struct('transition', m, 'embedding', emb, 'trainingTrialIDs', string({train.trials.TrialID}), ...
                    'testTrialIDs', string({test.trials.TrialID}), 'innerLoss', losses(:, h));
            end
        catch ex
            failures{end+1} = struct('fold', f, 'message', ex.message, 'identifier', ex.identifier);  %#ok<AGROW>
        end
    end
    skill = nan(numel(H), 1);
    ok = sums(:, 3) > 0;
    skill(ok) = 1-sums(ok, 1)./sums(ok, 3);
    r.estimates = struct('horizonCurve', table(H, sums(:, 1), sums(:, 2), sums(:, 3), sums(:, 4), sums(:, 1)./sums(:, 5), skill, ...
        'VariableNames', {'HorizonSeconds', 'SSE', 'MeanSSE', 'PersistenceSSE', 'TaskTemplateSSE', 'MSE', 'SkillPersistence'}), ...
        'models', {fitted}, 'mode', p.Mode, 'predictionType', p.PredictionType, 'failures', {failures}, ...
        'featureBoundary', 'supplied full-trial states (retrospective)', 'targetBoundary', 'same-coordinate future posterior state', ...
        'futureCorruptionTestStatus', 'notApplicable_retrospective', 'weighting', 'equalTrial; weighted SSE, not integer sample counts');
    if causal
        r.estimates.featureBoundary = 'fixed-model inference using raw observations <= origin';
        r.estimates.targetBoundary = 'fixed-model inference using raw observations <= target time';
        r.estimates.futureCorruptionTestStatus = 'covered by implementation regression test; not automatically tested on each dataset';
    end
    r.diagnostics.splitManifest = manifest;
    if ~isempty(rows)
        r.byFold = vertcat(rows{:});
        r.byTime = vertcat(trialRows{:});
        r.byTrial = metrics.internal.trialSummary(r.byTime, 'flow');
    end
    coverage = nnz(~cellfun(@isempty, fitted))/numel(fitted);
    % No horizon cherry-picking: primary is the first explicitly ordered horizon.
    r = metrics.internal.finish(r, skill(1), 'skillPersistence_firstPrespecifiedHorizon', coverage);
end

function prediction = taskTemplate(train, testRows)
% taskTemplate Training-only exact-time mean, no interpolation.
    d = size(train.trials(1).Z, 2);
    prediction = nan(size(testRows.Y));
    for k = 1:numel(testRows.targetTime)
        values = zeros(0, d);
        for j = 1:numel(train.trials)
            tr = train.trials(j);
            ix = find(abs(tr.timeSeconds-testRows.targetTime(k)) <= 1e-10 & tr.valid);
            values = [values;tr.Z(ix, :)];  %#ok<AGROW>
        end
        if ~isempty(values)
            prediction(k, :) = mean(values, 1);
        end
    end
end
