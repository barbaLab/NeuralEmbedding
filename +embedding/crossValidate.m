function out = crossValidate(D, methods, dims, opts)
% CROSSVALIDATE Nested whole-trial CV with leave-neuron-out test prediction.
% Evaluates within-session neural prediction, not generalization to animals.
    perfScope = performance.recordStage('embedding.crossValidate');  %#ok<NASGU>
    if nargin < 4
        opts = struct();
    end
    opts = embedding.cvOptions(opts);
    D = datareader.trials(D);
    dims = unique(dims(:)');
    methods = upper(string(methods));
    methods = methods(:);
    validateattributes(dims, {'numeric'}, {'vector', 'real', 'finite', 'integer', 'positive', 'nonempty'});
    assert(~isempty(methods) && all(ismember(methods, ["PCA", "FA", "GPFA"])), ...
        'embedding:Method', 'Choose PCA, FA and/or GPFA.');
    base = embedding.options(opts.fitOptions);

    % Reuse one outer trial partition across methods and candidate dimensions.
    if ~isempty(opts.splitRegistry)
        assert(isempty(opts.outerFoldId), 'embedding:Registry', 'Use either a registry or explicit outer IDs.');
        [outer, opts.outerFolds] = embedding.registryFolds(opts.splitRegistry, opts.trialKeys);
        assert(numel(outer) == numel(D), 'embedding:RegistryKeys', 'One registry key per trial is required.');
        [~, ix] = ismember(string(opts.trialKeys(:)), opts.splitRegistry.manifest.sample_id);
        opts.groupIds = opts.splitRegistry.groups(ix);
    elseif isempty(opts.outerFoldId)
        outer = embedding.folds(numel(D), opts.outerFolds, opts.seed, opts.foldMode, opts.groupIds);
    else
        outer = opts.outerFoldId(:);
        assert(numel(outer) == numel(D) && all(ismember(outer, 1:opts.outerFolds)) && ...
            numel(unique(outer)) == opts.outerFolds, 'embedding:Folds', 'Invalid outer fold IDs.');
        if ~isempty(opts.groupIds)
            assert(numel(opts.groupIds) == numel(D), 'embedding:Groups', 'One group ID per trial is required.');
            groups = string(opts.groupIds(:));
            for g = unique(groups)'
                assert(numel(unique(outer(groups == g))) == 1, 'embedding:Folds', ...
                    'Dependent trials cross outer folds.');
            end
        end
    end
    if isempty(opts.groupIds)
        opts.groupIds = (1:numel(D))';
    end
    n = numel(methods)*opts.outerFolds;
    results = cell(n, 1);
    if opts.useParallel
        assert(license('test', 'Distrib_Computing_Toolbox'), 'embedding:Parallel', ...
            'Parallel Computing Toolbox is unavailable.');
        parfor job = 1:n
            results{job} = runFold(job, D, methods, dims, opts, base, outer);
        end
    else
        for job = 1:n
            results{job} = runFold(job, D, methods, dims, opts, base, outer);
        end
    end
    out = struct('outerFoldId', outer, 'options', opts, 'candidateDimensions', dims, ...
        'methods', methods, 'folds', {results}, 'scope', 'Within-session whole-trial nested neural prediction');
    rows = cell(n, 1);
    for j = 1:n
        r = results{j};
        rows{j} = table(string(r.method), r.fold, r.selectedDimension, r.score.mse, ...
            r.score.r2Constant, r.score.r2Event, r.score.nUnits, r.converged, string(r.error), ...
            'VariableNames', {'method', 'fold', 'dimension', 'mse', 'r2Constant', 'r2Event', 'nUnits', ...
                'converged', 'error'});
    end
    out.summary = vertcat(rows{:});
    if ~isempty(opts.splitRegistry)
        out.provenanceStatus = opts.splitRegistry.status;
        out.registryHash = opts.splitRegistry.registryHash;
        out.summary.provenance_status = repmat(out.provenanceStatus, height(out.summary), 1);
    end
end

function r = runFold(job, D, methods, dims, opts, base, outer)
    m = ceil(job/opts.outerFolds);
    f = mod(job-1, opts.outerFolds)+1;
    % Inner tuning can see only this outer fold's training groups.
    train = D(outer ~= f);
    test = D(outer == f);
    groups = opts.groupIds(outer ~= f);
    r = struct('method', methods(m), 'fold', f, 'selectedDimension', NaN, 'converged', false, ...
        'score', struct('mse', NaN, 'r2Constant', NaN, 'r2Event', NaN, 'nUnits', NaN), ...
        'innerScores', [], 'innerErrors', {{}}, 'model', [], 'error', '');
    try
        ki = opts.innerFolds;
        if isempty(opts.splitRegistry)
            inner = embedding.folds(numel(train), ki, opts.seed+f, opts.foldMode, groups);
        else
            [inner, ki] = embedding.registryFolds(opts.splitRegistry, opts.trialKeys(outer ~= f), f);
        end
        backends = performance.backends();
        if isfield(opts, 'performance')
            backends = opts.performance;
        end
        prepared = {};
        if backends.PreparedFolds
            prepOptions = base;
            if methods(m) ~= "PCA"
                prepOptions.smoothWidthMs = 0;
            end
            prepared = embedding.internal.foldPreparations(train, methods(m), prepOptions, inner, groups, ...
                backends.MaxPreparedBytes);
        end
        losses = inf(numel(dims), ki);
        errors = cell(size(losses));
        for k = 1:numel(dims)
            for g = 1:ki
                try
                    p = base;
                    p.dimension = dims(k);
                    p.seed = opts.seed+10000*m+100*f+g;
                    if methods(m) ~= "PCA"
                        p.smoothWidthMs = 0;
                    end
                    if isempty(prepared)
                        model = embedding.fit(train(inner ~= g), methods(m), p, backends);
                    else
                        q = prepared{g};
                        if isfield(q, 'PreparationError')
                            error(q.Identifier, '%s', q.PreparationError);
                        end
                        model = embedding.internal.fitPrepared(q, methods(m), p, backends);
                    end
                    s = embedding.predictionScore(model, train(inner ~= g), train(inner == g), ...
                        performance.predictionOptions(methods(m), backends));
                    if ~model.fitDiagnostics.converged
                        error('embedding:Unconverged', 'Candidate did not converge within the iteration budget.');
                    end
                    losses(k, g) = s.mse;
                catch ex
                    errors{k, g} = ex.message;
                end
            end
        end
        r.innerScores = losses;
        r.innerErrors = errors;
        r.innerFoldId = inner;
        [score, k] = min(mean(losses, 2));
        assert(isfinite(score), 'embedding:CVFailed', ...
            'No candidate converged in every inner fold. Inspect innerErrors.');
        r.selectedDimension = dims(k);
        p = base;
        p.dimension = dims(k);
        p.seed = opts.seed+10000*m+100*f;
        if methods(m) ~= "PCA"
            p.smoothWidthMs = 0;
        end
        r.model = embedding.fit(train, methods(m), p, backends);
        r.converged = r.model.fitDiagnostics.converged;
        r.score = embedding.predictionScore(r.model, train, test, ...
            performance.predictionOptions(methods(m), backends));
        if ~r.converged
            r.error = 'Outer refit did not converge; score is diagnostic only.';
        end
    catch ex
        r.error = ex.message;
    end
end
