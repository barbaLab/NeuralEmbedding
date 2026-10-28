function r = trajectoryLength(in, p, r)
    normal = metrics.internal.radius(in, p);
    r.normalization = normal;
    n = numel(in.trials);
    L = zeros(n, 1);
    duration = zeros(n, 1);
    possible = zeros(n, 1);
    used = zeros(n, 1);
    for j = 1:n
        tr = in.trials(j);
        [~, window, dt] = metrics.internal.grid(tr, p);
        pair = window(1:end-1) & window(2:end);
        valid = pair & tr.valid(1:end-1) & tr.valid(2:end);
        v = sqrt(sum(diff(tr.Z).^2, 2));
        L(j) = sum(v(valid));
        duration(j) = sum(valid)*dt;
        possible(j) = sum(pair);
        used(j) = sum(valid);
    end
    r.byTrial = metrics.internal.idTable(in, (1:n)');
    r.byTrial.RawLength = L;
    r.byTrial.NormalizedLength = L/normal.denominator;
    r.byTrial.MeanSpeed = L./duration;
    r.byTrial.DurationSeconds = duration;
    r.estimates = struct('rawMedian', metrics.internal.quantile(L, ones(n, 1), .5), 'normalizer', normal.S, ...
        'definition', 'Sum of sampled Euclidean segment lengths; no extra dt factor.');
    if normal.denominator == 0 || any(duration == 0)
        r = metrics.internal.fail(r, 'insufficientData', 'degenerateSupport', ...
            'Zero radius or no valid trajectory segments.');
        return;
    end
    r.units = string(in.coordinates.units);
    if ~strcmp(p.Normalize, 'none')
        r.units = "dimensionless";
    end
    r = metrics.internal.finish(r, r.estimates.rawMedian/normal.denominator, 'medianTrialPathLength', ...
        sum(used)/max(1, sum(possible)));
end
