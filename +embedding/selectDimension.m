function selection = selectDimension(D, method, dims, opts)
% SELECTDIMENSION Training-only whole-trial CV for dimension selection.
% Uses embedding.cvOptions defaults; report crossValidate outer scores for
% performance. Supports the same count inputs as fit, including numeric 3-D.
    perfScope = performance.recordStage('embedding.selectDimension');  %#ok<NASGU>
    if nargin < 4
        opts = struct();
    end
    opts = embedding.cvOptions(opts);
    D = datareader.trials(D);
    method = upper(validatestring(method, {'PCA', 'FA', 'GPFA'}));
    validateattributes(dims, {'numeric'}, {'vector', 'real', 'finite', 'integer', 'positive', 'nonempty'});
    dims = unique(dims(:)');
    if isempty(opts.splitRegistry)
        fold = embedding.folds(numel(D), opts.innerFolds, opts.seed, opts.foldMode, opts.groupIds);
    else
        [fold, opts.innerFolds] = embedding.registryFolds(opts.splitRegistry, opts.trialKeys, 0);
        assert(numel(fold) == numel(D), 'embedding:RegistryKeys', 'One registry key per trial is required.');
    end
    backends = performance.backends();
    if isfield(opts, 'performance')
        backends = opts.performance;
    end
    prepared = {};
    if backends.PreparedFolds
        p = opts.fitOptions;
        if method ~= "PCA"
            p.smoothWidthMs = 0;
        end
        prepared = embedding.internal.foldPreparations(D, method, p, fold, opts.groupIds, ...
            backends.MaxPreparedBytes);
    end
    n = numel(dims)*opts.innerFolds;
    losses = inf(n, 1);
    errors = cell(n, 1);
    if opts.useParallel
        assert(license('test', 'Distrib_Computing_Toolbox'), 'embedding:Parallel', ...
            'Parallel Computing Toolbox is unavailable.');
        parfor job = 1:n
            [losses(job), errors{job}] = candidate(job, D, method, dims, fold, opts, prepared, backends);
        end
    else
        for job = 1:n
            [losses(job), errors{job}] = candidate(job, D, method, dims, fold, opts, prepared, backends);
        end
    end
    losses = reshape(losses, numel(dims), opts.innerFolds);
    errors = reshape(errors, size(losses));
    [best, k] = min(mean(losses, 2));
    selection = struct('dimension', NaN, 'dims', dims, 'mse', losses, 'errors', {errors}, 'foldId', fold, ...
        'options', opts);
    if ~isempty(opts.splitRegistry)
        selection.provenanceStatus = opts.splitRegistry.status;
        selection.registryHash = opts.splitRegistry.registryHash;
    end
    if isfinite(best)
        selection.dimension = dims(k);
    end
end
function [loss, message] = candidate(job, D, method, dims, fold, opts, prepared, backends)
    [k, f] = ind2sub([numel(dims), opts.innerFolds], job);
    loss = Inf;
    message = '';
    try
        p = opts.fitOptions;
        p.dimension = dims(k);
        p.seed = opts.seed+f;
        if method ~= "PCA"
            p.smoothWidthMs = 0;
        end
        if isempty(prepared)
            model = embedding.fit(D(fold ~= f), method, p, backends);
        else
            q = prepared{f};
            if isfield(q, 'PreparationError')
                error(q.Identifier, '%s', q.PreparationError);
            end
            model = embedding.internal.fitPrepared(q, method, p, backends);
        end
        acceptance = embedding.fitAcceptance(model);
        assert(acceptance.accepted, 'embedding:Unconverged', '%s', acceptance.reason);
        score = embedding.predictionScore(model, D(fold ~= f), D(fold == f), ...
            performance.predictionOptions(method, backends));
        loss = score.mse;
    catch ex
        message = ex.message;
    end
end
