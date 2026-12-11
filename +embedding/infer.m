function out = infer(model, D, observedUnits, unitIds, options)
% INFER Infer latent states from a fitted model on new trials.
%
%   DESCRIPTION
%       Given a fitted model, infer latent states for new count trials,
%       optionally masking a subset of test units. Masked values never
%       enter inference.
%
%       The returned prediction is in transformed count units
%       ('sqrt counts' if transform='sqrt'), with training centring and
%       scaling undone, for the model's retained units.
%
%   INPUTS:
%       model           — fitted model struct from embedding.fit
%       D               — cell array of count trials (nUnits x nBins)
%       observedUnits   — (optional) original-row logical mask of observed units
%       unitIds         — (optional) unit ID vector matching training order
%       options         — (optional) scalar struct, GPFA_* models only:
%                         ForceInference (false): GPFA_MGPLVM optimizes the
%                           test-latent posterior even for the identical
%                           training counts instead of replaying them.
%                         Inference: struct overriding the infer*/scoreMcSamples
%                           fields of options.gpfaBackend; fitted parameters
%                           are never changed.
%
%   OUTPUTS:
%       out.latent               — per-trial latent states (orthogonalized)
%       out.nativeLatent         — per-trial latent states (pre-orthogonalization)
%       out.prediction           — per-trial predicted transformed counts
%       out.posteriorCovariance  — per-trial posterior covariance (empty for PCA)
%       out.observedLogLikelihood — log-likelihood of observed units (GPFA only)
%       out.unitIds              — retained unit IDs
%       out.observedUnits        — observed-unit mask
%       out.observationSpace     — description of output space
%       out.inference            — GPFA_* backend inference diagnostics
%
%   USAGE:
%       out = infer(model, D);
%       out = infer(model, D, observedUnits);

    perfScope = performance.recordStage('embedding.infer');  %#ok<NASGU>
    assert(model.schemaVersion == 2, ...
        'embedding:Schema', 'Refit with the current model format.');
    if nargin < 5
        options = struct();
    end

    D = datareader.trials(D);
    n = numel(model.unitMask);

    assert(size(D{1}, 1) == n, ...
        'embedding:Units', 'Input row count differs from training.');

    if nargin >= 4 && ~isempty(unitIds)
        assert(isequal(string(unitIds(:)), model.inputUnitIds), ...
            'embedding:UnitOrder', 'Matched unit IDs/order differ from training.');
    end

    if nargin < 3 || isempty(observedUnits)
        observedUnits = true(n, 1);
    end
    assert(islogical(observedUnits) && numel(observedUnits) == n, ...
        'embedding:Mask', 'observedUnits must be an original-row logical mask.');
    observedUnits = observedUnits(:);
    obs = observedUnits(model.unitMask);
    assert(any(obs), 'embedding:Mask', 'No retained observations remain.');

    if startsWith(model.method, 'GPFA_')
        known = struct('ForceInference', false, 'Inference', struct());
        assert(isstruct(options) && isscalar(options) && ...
            isempty(setdiff(fieldnames(options), fieldnames(known))), ...
            'embedding:InferOptions', 'Unknown inference option; see help embedding.infer.');
        for f = string(fieldnames(known))'
            if ~isfield(options, f)
                options.(f) = known.(f);
            end
        end
        validateattributes(options.ForceInference, {'logical'}, {'scalar'});
        model = embedding.internal.withInferenceOptions(model, options.Inference);
        out = embedding.internal.inferAlternativeGPFA(model, D, observedUnits, options.ForceInference);
        return
    end
    assert(isstruct(options) && isscalar(options) && ...
        isempty(setdiff(fieldnames(options), {'ForceInference', 'Inference'})) && ...
        (~isfield(options, 'Inference') || isempty(fieldnames(options.Inference))), ...
        'embedding:InferOptions', 'Inference options apply only to the GPFA_* backends.');

    % Zero masked units
    for k = 1:numel(D)
        D{k}(~observedUnits, :) = 0;
    end

    % Transform
    Y = embedding.transform(D, model);

    % Initialize output struct
    out = struct(...
        'latent', {{}}, ...
        'nativeLatent', {{}}, ...
        'prediction', {{}}, ...
        'posteriorCovariance', {{}}, ...
        'observedLogLikelihood', NaN, ...
        'unitIds', model.unitIds, ...
        'observedUnits', observedUnits, ...
        'observationSpace', [model.options.transform, ' counts']);

    % GPFA: compute observed log-likelihood
    if strcmp(model.method, 'GPFA')
        pars = model.params;
        pars.C = pars.C(obs, :);
        pars.d = pars.d(obs);
        pars.R = pars.R(obs, obs);
        YY = cellfun(@(x) x(obs, :), Y, 'UniformOutput', false);
        [seq, ll] = embedding.GPFA.core_gpfa.exactInferenceWithLL(...
            embedding.internal.sequence(YY), pars, 'getLL', true);
        out.observedLogLikelihood = ll;
    end

    % Per-trial inference
    for k = 1:numel(D)
        switch model.method
            case 'PCA'
                C = model.loadings(obs, :);
                z = pinv(C) * (Y{k}(obs, :) - model.observationMean(obs));
                pred = model.loadings * z + model.observationMean;
                V = [];

            case 'FA'
                C = model.params.C(obs, :);
                R = model.params.R(obs, obs);
                V = (eye(size(C, 2)) + C' * (R \ C)) \ eye(size(C, 2));
                z = V * C' * (R \ (Y{k}(obs, :) - model.params.d(obs)));
                pred = model.params.C * z + model.params.d;
                V = repmat(V, 1, 1, size(z, 2));

            case 'GPFA'
                z = seq(k).xsm;
                V = seq(k).Vsm;
                pred = model.params.C * z + model.params.d;
        end

        out.nativeLatent{k, 1} = z;
        out.latent{k, 1} = model.orthTransform * z;
        out.prediction{k, 1} = pred .* model.scale + model.mean;

        if isempty(V)
            out.posteriorCovariance{k, 1} = [];
        else
            VV = zeros(size(V));
            for t = 1:size(V, 3)
                VV(:, :, t) = model.orthTransform * V(:, :, t) * model.orthTransform';
            end
            out.posteriorCovariance{k, 1} = VV;
        end
    end
end
