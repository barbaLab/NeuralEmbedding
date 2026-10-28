function r = taskPhaseDecoding(in, p, r)
    if strcmp(p.EvaluationScope, 'fullyCrossValidated')
        r.counts.dimensions = p.Dimension;
        r.coordinates.name = 'foldFittedOrthogonalObservation';
        r.coordinates.supervision = 'unsupervised';
    end
    assert(strcmp(p.Classifier, 'ridgeLeastSquares'), 'metrics:Unsupported', ...
        'Only the named ridgeLeastSquares linear classifier is implemented.');
    assert(strcmp(p.Weighting, 'equalTrial'), 'metrics:Options', 'Supported weighting: equalTrial.');
    classes = string(p.ClassNames(:));
    K = numel(classes);
    assert(K >= 2 && numel(unique(classes)) == K && all(strlength(classes) > 0), 'metrics:Options', ...
        'Prespecify at least two unique ClassNames.');
    validateattributes(p.RidgeGrid, {'numeric'}, {'vector', 'finite', 'nonnegative', 'nonempty'});
    lambda = sort(unique(p.RidgeGrid));
    [fold, manifest] = metrics.internal.foldPlan(in, p.OuterFolds, p.Seed, p.FoldMode, p.FoldID);
    confusion = zeros(K);
    rawConfusion = zeros(K);
    records = {};
    fitted = cell(p.OuterFolds, 1);
    failures = {};
    foldRows = {};
    for f = 1:p.OuterFolds
        trainIndex = find(fold ~= f);
        testIndex = find(fold == f);
        sub = metrics.internal.subset(in, trainIndex);
        try
            inner = metrics.internal.foldPlan(sub, p.InnerFolds, p.Seed+f, p.FoldMode, []);
            losses = zeros(numel(lambda), 1);
            for g = 1:p.InnerFolds
                [train, test] = metrics.internal.represent(sub, find(inner ~= g), find(inner == g), p, false);
                a = metrics.internal.supervisedRows(train, p, 'decode', 0);
                b = metrics.internal.supervisedRows(test, p, 'decode', 0);
                assert(numel(unique(a.label)) == K, 'metrics:Insufficient', ...
                    'An inner training split lacks prespecified classes.');
                for l = 1:numel(lambda)
                    m = metrics.internal.ridgeFit(a.X, a.Y, a.weight, lambda(l));
                    [~, pred] = max(metrics.internal.ridgePredict(m, b.X), [], 2);
                    C = accumarray([b.label, pred], b.weight, [K K]);
                    support = sum(C, 2);
                    assert(all(support > 0), 'metrics:Insufficient', ...
                        'Inner validation lacks a prespecified class.');
                    losses(l) = losses(l)+1-mean(diag(C)./support);
                end
            end
            [~, best] = min(losses);
            [train, test, emb] = metrics.internal.represent(in, trainIndex, testIndex, p, false);
            a = metrics.internal.supervisedRows(train, p, 'decode', 0);
            b = metrics.internal.supervisedRows(test, p, 'decode', 0);
            assert(numel(unique(a.label)) == K, 'metrics:Insufficient', ...
                'Outer training lacks a prespecified class.');
            m = metrics.internal.ridgeFit(a.X, a.Y, a.weight, lambda(best));
            [~, pred] = max(metrics.internal.ridgePredict(m, b.X), [], 2);
            C = accumarray([b.label, pred], b.weight, [K K]);
            confusion = confusion+C;
            rawConfusion = rawConfusion+accumarray([b.label, pred], 1, [K K]);
            ids = metrics.internal.idTable(test, b.trial);
            ids.TimeSeconds = b.time;
            ids.TaskEpoch = classes(b.label);
            ids.PredictedEpoch = classes(pred); ids.Weight = b.weight; ids.Fold = repmat(f, height(ids), 1); records{end+1} = ids;  %#ok<AGROW>
            fitted{f} = struct('classifier', m, 'embedding', emb, 'trainingTrialIDs', string({train.trials.TrialID}), ...
                'testTrialIDs', string({test.trials.TrialID}), 'innerLoss', losses);
            foldRows{end+1} = table(f, lambda(best), height(ids), 'VariableNames', {'Fold', 'Lambda', 'NPoints'});  %#ok<AGROW>
        catch ex
            failures{end+1} = struct('fold', f, 'message', ex.message, 'identifier', ex.identifier);  %#ok<AGROW>
        end
    end
    support = sum(confusion, 2);
    recall = diag(confusion)./support;
    value = NaN;
    if all(support > 0)
        value = mean(recall);
    end
    r.estimates = struct('classes', classes, 'confusion', confusion, 'rawConfusionCounts', rawConfusion, 'classSupport', support, ...
        'classRecall', recall, 'models', {fitted}, 'failures', {failures}, 'classifier', p.Classifier, ...
        'embeddingSupervision', in.coordinates.supervision, 'weighting', 'equalTrial');
    r.diagnostics.splitManifest = manifest;
    if ~isempty(records)
        r.byTime = vertcat(records{:});
        r.byFold = vertcat(foldRows{:});
        r.byTrial = metrics.internal.trialSummary(r.byTime, 'decode');
    end
    if ~strcmp(in.coordinates.supervision, 'unsupervised')
        r.warnings(end+1) = struct('code', "supervisedEmbedding", 'message', ...
            "Decoder performance is not independent corroboration of labels used to learn this embedding.");
    end
    r = metrics.internal.finish(r, value, 'pooledOutOfFoldBalancedAccuracy', nnz(~cellfun(@isempty, ...
        fitted))/numel(fitted));
end
