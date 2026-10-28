function r = effectiveDimensionality(in, p, r)
    assert(strcmp(p.BiasCorrection, 'none'), 'metrics:Unsupported', ...
        'Use the separately gated biasCorrectedPR capability.');
    p.Target = validatestring(p.Target, {'latentOccupancy', 'sharedObservation', 'observedPopulation'});
    switch p.Target
        case 'sharedObservation'
            assert(isempty(p.Dimensions), 'metrics:Options', ...
                'Dimensions selects empirical latent occupancy, not arbitrary loading columns.');
            a = metrics.modelAdapter(in.model);
            assert(a.capabilities.hasLatentMarginalCovariance, 'metrics:Unsupported', ...
                'Shared covariance K0 is unavailable.');
            [K, ~] = metrics.internal.psd(a.K0);
            C = a.C*K*a.C';
        otherwise
            source = in;
            if strcmp(p.Target, 'observedPopulation')
                assert(isempty(p.Dimensions), 'metrics:Options', ...
                    'Select observed units upstream, not through latent Dimensions.');
                assert(isfield(in, 'observations'), 'metrics:Unsupported', ...
                    'Provide explicitly transformed observations (time x neuron cells).');
                for j = 1:numel(source.trials)
                    assert(isequal(size(in.observations{j}, 1), size(source.trials(j).Z, 1)), ...
                        'metrics:Dimensions', 'Observation rows must align exactly with trajectory time rows.');
                    source.trials(j).Z = in.observations{j};
                end
            end
            a = metrics.internal.points(source, p, false);
            X = a.Z(a.valid, :);
            w = a.weight(a.valid);
            assert(~isempty(X), 'metrics:Insufficient', 'No eligible covariance observations.');
            w = w/sum(w);
            X = X-X(1, :);
            X = X-sum(X.*w, 1);
            scale = max(abs(X), [], 'all');
            if scale == 0
                C = zeros(size(X, 2));
            else
                C = (X/scale)'*((X/scale).*w)*scale^2;
            end
    end
    [C, e] = metrics.internal.psd(C);
    s = max(e);
    value = NaN;
    if s > 0
        value = diagnostics.ParticipationRatio(C, struct('input', 'covariance'));
    end
    r.estimates = struct('target', p.Target, 'covariance', C, 'eigenvalues', e, 'trace', sum(e), ...
        'squaredEigenvalueSum', sum(e.^2), 'retainedDimension', size(C, 1), 'numericalRank', rank(C), ...
        'weighting', 'equalTrial_durationWeighted_populationCovariance', 'biasCorrection', 'none');
    r = metrics.internal.finish(r, value, 'participationRatio');
    if ~isfinite(value)
        r = metrics.internal.fail(r, 'insufficientData', 'zeroCovariance', 'Participation ratio is undefined.');
    end
end
