function result = embedding_workflow()
% EMBEDDING_WORKFLOW Reader, explicit settings, fitted model and diagnostics.
% Synthetic data only; no animal-level biological inference.
    stream = RandStream('mt19937ar', 'Seed', 125);
    counts = arrayfun(@(~)randi(stream, 6, 6, 30)-1, (1:12)', 'UniformOutput', false);
    data = datareader.read(counts, struct('fs', 50, 'area', repmat("example", 6, 1), ...
        'condition', repmat("task", 12, 1), 'unitIds', "unit"+string((1:6)'), ...
        'trialIds', "trial"+string((1:12)')));
    p = embedding.options(struct('dimension', 2, 'binWidthMs', data.sampleWidthMs, 'unitIds', data.unitIds));
    [model, latent] = embedding.fit(data.counts, 'PCA', p);
    cvOptions = embedding.cvOptions(struct('outerFolds', 3, 'innerFolds', 2, ...
        'groupIds', data.groupIds, 'fitOptions', p));
    validation = embedding.crossValidate(data.counts, 'PCA', [1 2], cvOptions);
    observations = cellfun(@sqrt, data.counts, 'UniformOutput', false);
    pr = diagnostics.ParticipationRatio(observations);
    pa = diagnostics.ParallelAnalysis(observations, struct('nShuffle', 25, 'seed', 125));
    % The class uses the same count reader and fit option names.
    ne = NeuralEmbedding(data, 'fitOptions', p);
    ne.findEmbedding('PCA');
    result = struct('data', data, 'model', model, 'latent', latent, 'validation', validation, ...
        'observedPR', pr, 'parallelAnalysis', pa, 'object', ne);
end
