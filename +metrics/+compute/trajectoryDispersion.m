function r = trajectoryDispersion(in, p, r)
    assert(strcmp(p.Template, 'leaveOneTrialOut'), 'metrics:Unsupported', ...
        'Only duplicate-aware leaveOneTrialOut templates are implemented.');
    n = numel(in.trials);
    t = in.trials(1).timeSeconds;
    Z = nan(numel(t), size(in.trials(1).Z, 2), n);
    valid = false(numel(t), n);
    for j = 1:n
        assert(isequal(in.trials(j).timeSeconds, t), 'metrics:Unsupported', ...
            'Common sampled time grid required; no implicit interpolation.');
        Z(:, :, j) = in.trials(j).Z;
        valid(:, j) = in.trials(j).valid;
    end
    ids = string({in.trials.OriginalTrialID});
    assert(numel(unique(ids)) >= 3, 'metrics:Insufficient', 'Dispersion needs at least three original trials.');
    [w, window] = metrics.internal.grid(in.trials(1), p);
    delta = nan(numel(t), n);
    contributors = zeros(numel(t), n);
    for j = 1:n
        other = ids ~= ids(j);
        for k = find(window)'
            take = other & valid(k, :);
            contributors(k, j) = numel(unique(ids(take)));
            if valid(k, j) && contributors(k, j) >= 2
                reference = Z(k, :, find(take, 1));
                template = reference+mean(Z(k, :, take)-reference, 3);
                delta(k, j) = norm(Z(k, :, j)-template);
            end
        end
    end
    curve = nan(numel(t), 1);
    complete = window & all(isfinite(delta), 2);
    for k = find(complete)'
        curve(k) = metrics.internal.quantile(delta(k, :), ones(n, 1), .5);
    end
    normal = metrics.internal.radius(in, p);
    r.normalization = normal;
    r.byTime = table(t(window), curve(window), curve(window)/normal.denominator, ...
        sum(isfinite(delta(window, :)), 2), complete(window), ...
        'VariableNames', {'TimeSeconds', 'RawDispersion', 'NormalizedDispersion', 'NTrials', 'Valid'});
    r.byTrial = metrics.internal.idTable(in, (1:n)');
    av = nan(n, 1);
    curves = cell(n, 1);
    for j = 1:n
        ok = window & isfinite(delta(:, j));
        curves{j} = delta(window, j);
        if any(ok)
            av(j) = sum(w(ok).*delta(ok, j))/sum(w(ok));
        end
    end
    r.byTrial.RawMean = av;
    r.byTrial.NormalizedMean = av/normal.denominator;
    r.byTrial.RawCurve = curves;
    r.estimates = struct('rawCurve', curve(window), 'normalizedCurve', curve(window)/normal.denominator, ...
        'rawMean', NaN, 'contributingOtherOriginalTrials', contributors(window, :), ...
        'quantileConvention', 'inverseWeightedECDF', 'aggregation', 'trialMedian_then_durationMean');
    if ~any(complete)
        r = metrics.internal.fail(r, 'insufficientData', 'noCommonSupport', 'No common valid temporal support.');
        return;
    end
    raw = sum(w(complete).*curve(complete))/sum(w(complete));
    r.estimates.rawMean = raw;
    if normal.denominator == 0 || ~isfinite(normal.denominator)
        r.estimates.normalizedMean = NaN;
        r = metrics.internal.fail(r, 'insufficientData', 'degenerateRadius', ...
            'Raw dispersion remains available; normalized dispersion is undefined.');
        return;
    end
    r.estimates.normalizedMean = raw/normal.denominator;
    r.units = string(in.coordinates.units);
    if ~strcmp(p.Normalize, 'none')
        r.units = "dimensionless";
    end
    r = metrics.internal.finish(r, raw/normal.denominator, 'medianTrialDistance_durationMean', ...
        sum(w(complete))/sum(w(window)));
end
