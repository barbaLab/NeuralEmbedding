function out = gpfaResult(model, raw, lengths, observedUnits)
% GPFARESULT Restore trial slices and observation units without changing axes.
    nBins = sum(lengths);
    dimension = model.options.dimension;
    assert(isequal(size(raw.native), [dimension, nBins]) && ...
        isequal(size(raw.latent), [dimension, nBins]) && ...
        isreal(raw.latent) && all(isfinite(raw.latent), 'all') && ...
        all(isfinite(raw.native), 'all'), 'embedding:GPFAOutput', ...
        'Backend returned invalid trajectory dimensions or values.');
    out = struct('latent', {cell(numel(lengths), 1)}, ...
        'nativeLatent', {cell(numel(lengths), 1)}, 'prediction', {cell(numel(lengths), 1)}, ...
        'posteriorCovariance', {cell(numel(lengths), 1)}, ...
        'observedLogLikelihood', raw.score, 'unitIds', model.unitIds, ...
        'observedUnits', observedUnits, 'observationSpace', [model.options.transform ' counts'], ...
        'metadata', model.backendInfo, 'fitDiagnostics', model.fitDiagnostics, ...
        'inference', struct());
    if isfield(raw, 'diagnostics')
        out.inference = raw.diagnostics;
    end
    first = 1;
    for ii = 1:numel(lengths)
        idx = first:first+lengths(ii)-1;
        out.nativeLatent{ii} = raw.native(:, idx);
        out.latent{ii} = raw.latent(:, idx);
        out.prediction{ii} = (model.params.C*raw.native(:, idx)+model.params.d) .* model.scale + model.mean;
        if ~isempty(raw.covariance)
            V = raw.covariance(:, :, idx);
            for tt = 1:lengths(ii)
                V(:, :, tt) = model.orthTransform*V(:, :, tt)*model.orthTransform';
            end
            out.posteriorCovariance{ii} = V;
        end
        first = first+lengths(ii);
    end
end

