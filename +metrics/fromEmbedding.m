function in = fromEmbedding(model, inference, counts, timeSeconds, metadata)
% FROMEMBEDDING Adapt fitted schema-2 model/inference without re-fitting.
    assert(isfield(model, 'schemaVersion') && model.schemaVersion == 2, 'metrics:Migration', ...
        'Refit legacy loading-only models before metric adaptation.');
    assert(numel(inference.latent) == numel(counts), 'metrics:Input', ...
        'Counts and latent trial identities must agree.');
    metadata.coordinates = struct('name', 'orthonormalObservation', 'units', [model.options.transform ' count analysis units'], ...
        'causal', false, 'supervision', 'unsupervised', 'latentTransform', model.orthTransform, ...
        'observationTransform', model.options.transform, 'featureScale', model.scale);
    metadata.preprocessing = model.options;
    if strcmp(model.method, 'GPFA_MGPLVM')
        metadata.coordinates.name = 'nativePosteriorMean';
        metadata.coordinates.units = 'latent GP units; descending ARD prior scale';
    end
    metadata.model = model;
    metadata.rawCounts = counts(:);
    metadata.unitIDs = model.inputUnitIds;
    if ~isfield(metadata, 'fitTrialIDs')
        metadata.fitTrialIDs = strings(0, 1);
    end
    Z = cellfun(@transpose, inference.latent, 'UniformOutput', false);
    in = metrics.input(Z, timeSeconds, metadata);
end
