function out = inferCausal(model, D, unitIDs)
% INFERCAUSAL Frozen-model prefix inference (causal, no future observations).
%
%   DESCRIPTION
%       For each time bin, infer using only observations at or before that
%       time. This is the causal counterpart of embedding.infer and is
%       expensive because it re-infers at every time point.
%
%       GPFA and smoothed PCA use exact prefix evaluation.
%       Unsmoothed FA/PCA use exact binwise inference (one call per trial).
%
%   INPUTS:
%       model   — fitted model from embedding.fit
%       D       — cell array of count trials
%       unitIDs — (optional) unit IDs; defaults to model.inputUnitIds
%
%   OUTPUTS:
%       out.latent   — per-trial latent states (NaN in first bin)
%       out.valid    — per-trial logical validity mask
%       out.algorithm — 'fixedModelPrefixInference'
%       out.informationBoundary — description of causal constraint
%
%   USAGE:
%       out = inferCausal(model, D);

    if nargin < 3
        unitIDs = model.inputUnitIds;
    end
    assert(ismember(string(model.method), ["PCA", "FA", "GPFA"]), ...
        'embedding:UnsupportedInference', ...
        'Causal prefix inference has not been validated for optional GPFA backends.');

    D = datareader.trials(D);
    assert(isequal(string(unitIDs(:)), model.inputUnitIds), ...
        'embedding:UnitOrder', 'Unit order differs from fitted model.');

    out = struct(...
        'latent', {cell(size(D))}, ...
        'valid', {cell(size(D))}, ...
        'informationBoundary', 'Observations at or before each physical-time origin', ...
        'algorithm', 'fixedModelPrefixInference', ...
        'futureCorruptionTest', 'see testMetrics');

    for j = 1:numel(D)
        T = size(D{j}, 2);
        Z = nan(model.options.dimension, T);

        if ~strcmp(model.method, 'GPFA') && model.options.smoothWidthMs == 0
            % Fast path: single infer per trial
            r = embedding.infer(model, D(j), [], unitIDs);
            Z(:, 2:end) = r.latent{1}(:, 2:end);
        else
            % Exact causal prefix: re-infer at each time point
            for k = 2:T
                r = embedding.infer(model, {D{j}(:, 1:k)}, [], unitIDs);
                Z(:, k) = r.latent{1}(:, end);
            end
        end

        out.latent{j} = Z;
        out.valid{j} = [false; true(T - 1, 1)];
    end
end
