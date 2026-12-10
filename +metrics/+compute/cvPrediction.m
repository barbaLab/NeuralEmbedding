function r = cvPrediction(in, p, r)
% CVPREDICTION Evaluate within-session masked prediction from raw count trials.
%   Nested mode pools outer-fold errors; selectionOnly reports tuning loss.
    assert(isscalar(string(p.Method)) && ismember(upper(string(p.Method)), ["PCA", "FA", "GPFA"]), ...
        'metrics:Unsupported', 'Masked neural prediction is implemented for PCA, FA and GPFA only.');
    assert(isfield(in, 'rawCounts'), 'metrics:Unsupported', ...
        'Raw count trials are required for refitted neural validation.');
    assert(numel(unique(string({in.trials.AnimalID}))) == 1 && numel(unique(string({in.trials.SessionID}))) == 1, ...
        'metrics:Unsupported', 'This neural validation backend supports within-session prediction only.');
    assert(all(arrayfun(@(x)all(x.valid), in.trials)), 'metrics:Unsupported', ...
        'Count CV requires complete observed trials; missing-bin inference is not implemented.');
    assert(isempty(p.Dimensions), 'metrics:Options', 'Use DimensionGrid for neural model selection.');
    counts = in.rawCounts;
    times = cell(size(counts));
    for j = 1:numel(counts)
        [~, mask, dt] = metrics.internal.grid(in.trials(j), p);
        assert(sum(mask) >= 2, 'metrics:Insufficient', 'Too few selected count bins.');
        counts{j} = counts{j}(:, mask);
        times{j} = in.trials(j).timeSeconds(mask);
    end
    [id, manifest, groups] = metrics.internal.foldPlan(in, p.OuterFolds, p.Seed, p.FoldMode, p.FoldID);
    fp = p.FitOptions;
    fp.binWidthMs = dt*1000;
    fp.unitIds = in.unitIDs;
    % Fold fits record their quality verdict; exclusion belongs to embedding.cvGate.
    opts = struct('design', "nested", 'folds', p.OuterFolds, 'innerFolds', p.InnerFolds, 'seed', p.Seed, ...
        'foldMode', p.FoldMode, 'groupIds', groups, 'fitOptions', fp, 'outerFoldId', id, ...
        'performance', performance.backends(p.Performance), ...
        'quality', struct('gate', false, 'refit', struct('maxAttempts', 1)));
    if p.UseParallel
        opts.execution = struct('ExecutionMode', 'cohort');
    end
    r.diagnostics.splitManifest = manifest;
    r.diagnostics.scoringTimeSeconds = times;
    if strcmp(p.Mode, 'selectionOnly')
        flat = opts;
        flat.design = "flat";
        flat.folds = p.InnerFolds;
        flat.outerFoldId = [];
        selection = embedding.crossValidate(counts, p.Method, p.DimensionGrid, flat);
        r.estimates = struct('selection', selection);
        r.evaluationScope = "selectionOnly";
        if isfinite(selection.selectedDimension)
            score = selection.byDimension.meanScore(selection.byDimension.selected);
            r = metrics.internal.finish(r, score, 'minimumInnerTuningMSE');
            r.units = "transformedCountSquared";
        end
        return;
    end
    assert(strcmp(p.Mode, 'nested'), 'metrics:Options', 'Mode must be nested or selectionOnly.');
    cv = embedding.crossValidate(counts, p.Method, p.DimensionGrid, opts);
    outerRows = find(cv.summary.stage == "outer");
    [~, order] = sort(cv.summary.fold(outerRows));
    outerRows = outerRows(order);
    r.byFold = cv.summary(outerRows, :);
    r.counts.dimensions = NaN;
    r.counts.candidateDimensions = p.DimensionGrid;
    r.diagnostics.innerSplitManifests = cell(p.OuterFolds, 1);
    for f = 1:p.OuterFolds
        % Each inner record's test trials carry its inner fold label.
        tab = manifest(id ~= f, :);
        train = find(id ~= f);
        fold = zeros(numel(train), 1);
        for k = find(cv.summary.stage == "inner" & cv.summary.outerFold == f & ...
                cv.summary.dimension == p.DimensionGrid(1))'
            [~, at] = ismember(cv.folds{k}.testTrialIdx, train);
            fold(at) = cv.folds{k}.fold;
        end
        tab.OuterFold = repmat(f, height(tab), 1);
        tab.Fold = fold;
        tab.Seed(:) = p.Seed+100*f;
        r.diagnostics.innerSplitManifests{f} = tab;
    end
    % Pool squared errors and denominators, rather than averaging fold-wise R-squared.
    totalSSE = 0;
    totalBaseline = 0;
    totalEvent = 0;
    n = 0;
    successful = 0;
    logDensity = 0;
    targets = cell(height(r.byFold), 1);
    foldSSE = nan(height(r.byFold), 1);
    foldBase = foldSSE;
    foldN = zeros(size(foldSSE));
    density = foldSSE;
    for f = 1:numel(outerRows)
        q = cv.folds{outerRows(f)};
        if ~q.fitConverged || strlength(string(q.error)) > 0
            continue;
        end
        totalSSE = totalSSE+q.scoreDetail.sse;
        totalBaseline = totalBaseline+q.scoreDetail.constantSSE;
        totalEvent = totalEvent+q.scoreDetail.eventSSE;
        n = n+q.scoreDetail.n;
        successful = successful+sum(id == f);
        foldSSE(f) = q.scoreDetail.sse;
        foldBase(f) = q.scoreDetail.constantSSE;
        foldN(f) = q.scoreDetail.n;
        targets{f} = q.model.unitIds;
        ids = metrics.internal.idTable(in, find(id == f));
        ids.Fold = repmat(f, height(ids), 1);
        r.byTrial = [r.byTrial;[ids q.scoreDetail.byTrial(:, 2:end)]];
        unit = q.scoreDetail.byUnit;
        unit.Fold = repmat(f, height(unit), 1);
        r.byUnit = [r.byUnit;unit];
        if p.PredictiveDensity && ~strcmpi(p.Method, 'PCA')
            density(f) = 0;
            if strcmp(opts.performance.Density, 'bulk')
                s = embedding.internal.conditionalCompositeDensity(q.model, counts(id == f), struct('Backend', 'bulk'));
                density(f) = s.sum;
            else
                for u = find(q.model.unitMask)'
                    observed = true(numel(q.model.unitMask), 1);
                    observed(u) = false;
                    s = embedding.predictiveLogDensity(q.model, counts(id == f), observed);
                    density(f) = density(f)+s.sum;
                end
            end
            logDensity = logDensity+density(f);
        end
    end
    r.byFold.SSE = foldSSE;
    r.byFold.ConstantBaselineSSE = foldBase;
    r.byFold.NEvaluated = foldN;
    r.byFold.HeldOutUnitIDs = targets;
    r.byFold.ConditionalCompositeLogDensity = density;
    sizes = unique(cellfun(@numel, targets(foldN > 0)));
    r.counts.units = NaN;
    if isscalar(sizes)
        r.counts.units = sizes;
    end
    value = NaN;
    if totalBaseline > 0
        value = 1-totalSSE/totalBaseline;
    end
    mse = NaN;
    if n > 0
        mse = totalSSE/n;
    end
    r.estimates = struct('MSE', mse, 'SSE', totalSSE, 'constantBaselineSSE', totalBaseline, ...
        'eventBaselineSSE', totalEvent, 'R2Constant', value, 'R2Event', NaN, 'NEvaluated', n, ...
        'conditionalCompositeLogDensity', NaN, 'densityDefinition', 'Sum of leave-one-neuron-out joint-trial conditional log densities; not a joint density across target neurons.', ...
        'cv', cv, 'comparisonMaskHash', performance.hash(targets, FieldOrder="asGiven"));
    if totalEvent > 0
        r.estimates.R2Event = 1-totalSSE/totalEvent;
    end
    if any(isfinite(density))
        r.estimates.conditionalCompositeLogDensity = logDensity;
    end
    if strcmpi(p.Method, 'PCA') && p.PredictiveDensity
        r.warnings(end+1) = struct('code', "unsupportedPredictiveDensity", 'message', ...
            "PCA exposes masked prediction but no fitted probabilistic density.");
    end
    r.evaluationScope = "fullyCrossValidated";
    r.randomness.foldManifest = manifest;
    r = metrics.internal.finish(r, value, 'pooledOutOfFoldR2_trainingConstant', successful/numel(counts));
end
