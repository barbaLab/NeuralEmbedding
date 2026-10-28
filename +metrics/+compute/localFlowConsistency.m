function r = localFlowConsistency(in, p, r)
    validateattributes(p.K, {'numeric'}, {'scalar', 'integer', 'positive'});
    p.NeighborUnit = validatestring(p.NeighborUnit, {'point', 'distinctTrial'});
    p.NeighborBackend = validatestring(p.NeighborBackend, {'sort', 'topK'});
    validateattributes(p.SpeedThreshold, {'numeric'}, {'scalar', 'finite', 'nonnegative'});
    assert(p.SpeedThreshold == 0 || ~strcmp(p.SpeedThresholdProvenance, 'numericalOnly'), ...
        'metrics:Options', 'A positive scientific speed threshold requires an explicit frozen-threshold provenance.');
    assert(isscalar(p.MaxRadius) && p.MaxRadius > 0, 'metrics:Options', 'MaxRadius must be positive.');
    a = metrics.internal.points(in, p, true);
    numericTol = 64*eps*max(a.speed(a.valid), [], 'omitnan');
    if isempty(numericTol)
        numericTol = 0;
    end
    eligible = a.valid & a.speed > max(numericTol, p.SpeedThreshold);
    good = find(eligible);
    F = nan(size(a.time));
    count = zeros(size(F));
    neighbors = cell(size(F));
    distances = neighbors;
    for first = 1:p.ChunkSize:numel(good)
        ix = good(first:min(first+p.ChunkSize-1, numel(good)));
        D = metrics.internal.distances(a.Z(ix, :), a.Z(good, :));
        for row = 1:numel(ix)
            q = ix(row);
            allowed = a.population(good) == a.population(q) & a.original(good) ~= a.original(q) & D(row, ...
                :)' <= p.MaxRadius^2;
            candidates = good(allowed);
            d = D(row, allowed)';
            count(q) = numel(candidates);
            if strcmp(p.NeighborBackend, 'topK')
                [selected, selectedDistance] = metrics.internal.exactNeighbors(d, a.original(candidates), ...
                    p.K, p.NeighborUnit);
                if isempty(selected)
                    continue;
                end
                candidates = candidates(selected);
                d = selectedDistance;
            else
                [d, order] = sort(d, 'ascend');
                candidates = candidates(order);  % stable IDs break ties
                if strcmp(p.NeighborUnit, 'distinctTrial')
                    [~, keep] = unique(a.original(candidates), 'stable');
                    keep = sort(keep);
                    candidates = candidates(keep);
                    d = d(keep);
                end
                if numel(candidates) < p.K
                    continue;
                end
                candidates = candidates(1:p.K);
                d = d(1:p.K);
            end
            cosines = (a.V(candidates, :)*a.V(q, :)')./(a.speed(candidates)*a.speed(q));
            assert(all(abs(cosines) <= 1+1e-10), 'metrics:Numerical', 'Invalid velocity cosine.');
            cosines = max(-1, min(1, cosines));
            F(q) = metrics.internal.quantile(cosines, ones(p.K, 1), .5);
            neighbors{q} = a.pointID(candidates);
            distances{q} = sqrt(d);
        end
    end
    r.byTime = metrics.internal.idTable(in, a.trial);
    r.byTime.TimeSeconds = a.time;
    r.byTime.FlowConsistency = F;
    r.byTime.Speed = a.speed;
    r.byTime.CandidateCount = count;
    r.byTime.Valid = isfinite(F);
    r.byTime.NeighborIDs = neighbors;
    r.byTime.NeighborDistances = distances;
    bt = metrics.internal.idTable(in, (1:numel(in.trials))');
    med = nan(height(bt), 1);
    for j = 1:height(bt)
        ix = a.trial == j & isfinite(F);
        if any(ix)
            med(j) = metrics.internal.quantile(F(ix), a.weight(ix), .5);
        end
    end
    bt.Median = med;
    r.byTrial = bt;
    r.estimates = struct('numericalSpeedTolerance', numericTol, ...
        'lowSpeedExcluded', sum(a.valid & ~eligible), 'unsupportedQueries', sum(eligible & ~isfinite(F)), ...
        'excludedFraction', 1-sum(isfinite(F))/max(1, sum(a.valid)), 'quantileConvention', 'inverseWeightedECDF');
    if ~all(isfinite(med))
        r = metrics.internal.fail(r, 'insufficientData', 'insufficientNeighbors', ...
            'At least one trial lacks K eligible cross-trial neighbors.');
        return;
    end
    r = metrics.internal.finish(r, metrics.internal.quantile(med, ones(size(med)), .5), ...
        'medianTrialMedian', sum(isfinite(F))/max(1, sum(eligible)));
end
