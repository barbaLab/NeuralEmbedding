function model = withInferenceOptions(model, overrides)
% WITHINFERENCEOPTIONS Apply inference-only backend settings to a model copy.
%   Only infer*/scoreMcSamples may change; the fitted population model, its
%   state and its fit options are untouched, so the caller's model is frozen.
    allowed = ["inferMaxSteps", "inferLearningRate", "inferBurnin", ...
        "inferMcSamples", "inferTolerance", "scoreMcSamples"];
    assert(isstruct(overrides) && isscalar(overrides), 'embedding:InferOptions', ...
        'Inference must be a scalar struct.');
    if isempty(fieldnames(overrides))
        return
    end
    assert(all(ismember(string(fieldnames(overrides)), allowed)), 'embedding:InferOptions', ...
        'Only %s may be overridden at inference.', strjoin(allowed, ', '));
    assert(strcmp(model.method, 'GPFA_MGPLVM'), 'embedding:InferOptions', ...
        'Test-time inference options apply only to GPFA_MGPLVM.');
    merged = model.options.gpfaBackend;
    for f = string(fieldnames(overrides))'
        merged.(f) = overrides.(f);
    end
    model.options.gpfaBackend = embedding.options(merged, "gpfaBackend");
end
