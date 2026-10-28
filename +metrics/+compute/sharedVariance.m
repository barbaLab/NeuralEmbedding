function r = sharedVariance(in, p, r)
    a = metrics.modelAdapter(in.model);
    assert(a.capabilities.hasPrivateCovariance && a.capabilities.hasLatentMarginalCovariance, ...
        'metrics:Unsupported', 'Backend does not expose both fitted private covariance and latent marginal covariance. PCA is not FA.');
    [K, ~] = metrics.internal.psd(a.K0);
    [R, ~] = metrics.internal.psd(a.R);
    [S, ~] = metrics.internal.psd(a.C*K*a.C');
    total = trace(S)+trace(R);
    denom = diag(S)+diag(R);
    frac = nan(size(denom));
    valid = denom > 0;
    frac(valid) = diag(S(valid, valid))./denom(valid);
    scale = a.scale(:);
    SC = S.*(scale*scale');
    RC = R.*(scale*scale');
    commonTotal = trace(SC)+trace(RC);
    r.estimates = struct('sharedTrace', trace(S), 'residualTrace', trace(R), 'totalTrace', total, ...
        'sharedCovariance', S, 'residualCovariance', R, 'K0', K, 'modelRank', rank(a.C), ...
        'analysisFraction', NaN, 'commonTransformedFraction', NaN, 'commonSharedTrace', trace(SC), ...
        'commonResidualTrace', trace(RC), 'observationTransform', a.observationTransform, ...
        'residualIsDiagonal', norm(R-diag(diag(R)), 'fro') <= 1e-10*max(norm(R, 'fro'), realmin));
    if total > 0
        r.estimates.analysisFraction = trace(S)/total;
    end
    if commonTotal > 0
        r.estimates.commonTransformedFraction = trace(SC)/commonTotal;
    end
    r.byUnit = table(a.unitIDs, diag(S), diag(R), frac, 'VariableNames', {'UnitID', 'SharedVariance', ...
        'ResidualVariance', 'Fraction'});
    value = r.estimates.analysisFraction;
    if strcmp(p.ObservationScale, 'commonTransformed')
        value = r.estimates.commonTransformedFraction;
    else
        assert(strcmp(p.ObservationScale, 'analysis'), 'metrics:Options', 'Unknown observation scale.');
    end
    r = metrics.internal.finish(r, value, 'populationTraceRatio');
    if total == 0
        r = metrics.internal.fail(r, 'insufficientData', 'zeroTotalVariance', ...
            'Shared/private fraction is undefined.');
    end
end
