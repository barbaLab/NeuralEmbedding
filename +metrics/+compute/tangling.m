function r = tangling(in, p, r)
    assert(strcmp(p.Variant, 'r03CrossTrialV1'), 'metrics:Unsupported', 'Unsupported tangling variant.');
    p.CandidatePairs = validatestring(p.CandidatePairs, {'crossTrial', 'all'});
    validateattributes(p.TemporalExclusionSeconds, {'numeric'}, {'scalar', 'nonnegative', 'finite'});
    normal = metrics.internal.radius(in, p);
    r.normalization = normal;
    if isempty(p.AbsoluteEpsilon)
        validateattributes(p.Alpha, {'numeric'}, {'scalar', 'finite', 'positive'});
        assert(normal.S2 > 0 && isfinite(normal.S2), 'metrics:Radius', 'degenerateRadius');
        epsilon = p.Alpha*2*normal.S2;
    else
        validateattributes(p.AbsoluteEpsilon, {'numeric'}, {'scalar', 'finite', 'positive'});
        epsilon = p.AbsoluteEpsilon;
        r.warnings(end+1) = struct('code', "absoluteEpsilon", 'message', ...
            "Absolute epsilon changes amplitude-scaling invariance unless co-transformed.");
    end
    a = metrics.internal.points(in, p, true);
    good = find(a.valid);
    Q = nan(size(a.time));
    count = zeros(size(Q));
    winner = strings(size(Q));
    for first = 1:p.ChunkSize:numel(good)
        ix = good(first:min(first+p.ChunkSize-1, numel(good)));
        ds = metrics.internal.distances(a.Z(ix, :), a.Z(good, :));
        dv = metrics.internal.distances(a.V(ix, :), a.V(good, :));
        allowed = a.population(ix) == a.population(good)';
        different = a.original(ix) ~= a.original(good)';
        if strcmp(p.CandidatePairs, 'crossTrial')
            allowed = allowed & different;
        else
            allowed = allowed & a.pointID(ix) ~= a.pointID(good)' & ...
                (different | abs(a.time(ix)-a.time(good)') > p.TemporalExclusionSeconds);
        end
        ratio = dv./(ds+epsilon);
        ratio(~allowed) = -Inf;
        count(ix) = sum(allowed, 2);
        [q, k] = max(ratio, [], 2);
        ok = count(ix) > 0;
        Q(ix(ok)) = q(ok);
        winner(ix(ok)) = a.pointID(good(k(ok)));
    end
    r.byTime = metrics.internal.idTable(in, a.trial);
    r.byTime.TimeSeconds = a.time;
    r.byTime.Q = Q;
    r.byTime.CandidateCount = count;
    r.byTime.Valid = isfinite(Q);
    r.byTime.MaximizerPointID = winner;
    bt = metrics.internal.idTable(in, (1:numel(in.trials))');
    med = nan(height(bt), 1);
    p90 = med;
    for j = 1:height(bt)
        ix = a.trial == j & isfinite(Q);
        if any(ix)
            med(j) = metrics.internal.quantile(Q(ix), a.weight(ix), .5);
            p90(j) = metrics.internal.quantile(Q(ix), a.weight(ix), .9);
        end
    end
    bt.Median = med;
    bt.P90 = p90;
    r.byTrial = bt;
    r.estimates = struct('alpha', p.Alpha, 'S2', normal.S2, 'epsilon', epsilon, 'pooledPointP90', NaN, ...
        'quantileConvention', 'inverseWeightedECDF', 'candidatePolicy', p.CandidatePairs);
    ok = isfinite(Q);
    if any(ok)
        r.estimates.pooledPointP90 = metrics.internal.quantile(Q(ok), a.weight(ok), .9);
    end
    if ~all(isfinite(p90))
        r = metrics.internal.fail(r, 'insufficientData', 'noCandidates', ...
            'At least one requested trial has no eligible tangling queries.');
        return;
    end
    r.diagnostics.derivative = struct('stencil', 'central_seconds', 'endpoints', 'unavailable', ...
        'smoothingSeconds', p.AdditionalSmoothingSeconds);
    r = metrics.internal.finish(r, metrics.internal.quantile(p90, ones(size(p90)), .5), 'medianTrialP90', ...
        sum(ok)/max(1, sum(a.valid)));
end
