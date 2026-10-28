function r = eventConvergence(in, p, r)
    validateattributes(p.PreWindow, {'numeric'}, {'real', 'finite', 'numel', 2});
    validateattributes(p.EventWindow, {'numeric'}, {'real', 'finite', 'numel', 2});
    assert(numel(p.PreWindow) == 2 && numel(p.EventWindow) == 2, 'metrics:Options', ...
        'Prespecify PreWindow and EventWindow.');
    assert(p.PreWindow(1) < p.PreWindow(2) && p.EventWindow(1) < p.EventWindow(2) && ...
        (p.PreWindow(2) < p.EventWindow(1) || p.EventWindow(2) < p.PreWindow(1)), ...
        'metrics:Options', 'Convergence windows must be increasing and nonoverlapping.');
    o = metrics.registry('trajectoryDispersion').defaultOptions;
    for f = string(fieldnames(o))'
        if isfield(p, f)
            o.(f) = p.(f);
        end
    end
    o.Window = [min([p.PreWindow p.EventWindow]) max([p.PreWindow p.EventWindow])];
    o.Normalize = 'none';
    d = metrics.evaluate(in, 'trajectoryDispersion', o);
    assert(~isempty(d.byTime), 'metrics:Insufficient', 'Dispersion curve unavailable.');
    t = d.byTime.TimeSeconds;
    D = d.byTime.RawDispersion;
    pre = t >= p.PreWindow(1) & t <= p.PreWindow(2);
    event = t >= p.EventWindow(1) & t <= p.EventWindow(2);
    r.byTime = d.byTime;
    r.byTrial = d.byTrial;
    r.normalization = struct('cancellation', ...
        'Any positive constant radius cancels exactly in the no-floor log contrast.');
    if ~all(d.diagnostics.support.CoversRequestedWindow)
        r = metrics.internal.fail(r, 'insufficientData', 'windowOutsideSupport', ...
            'Requested event windows extend beyond observed trial support.');
        return;
    end
    assert(any(pre) && any(event), 'metrics:Insufficient', 'Both convergence windows need sampled support.');
    if ~all(d.byTime.Valid(pre | event))
        r = metrics.internal.fail(r, 'insufficientData', 'incompleteWindow', ...
            'Both windows must use the same complete trial population.');
        return;
    end
    fraction = 0;
    if ~isempty(p.DispersionFloor)
        validateattributes(p.DispersionFloor, {'numeric'}, {'scalar', 'finite', 'positive'});
        assert(strlength(string(p.FloorRationale)) > 0, 'metrics:Options', ...
            'A floor needs an explicit scientific rationale and units.');
        fraction = mean(D(pre | event) < p.DispersionFloor);
        D = max(D, p.DispersionFloor);
    end
    if any(D(pre | event) <= 0)
        r = metrics.internal.fail(r, 'insufficientData', 'zeroDispersion', ...
            'Default log contrast is undefined at zero dispersion.');
        return;
    end
    preLog = mean(log(D(pre)));
    eventLog = mean(log(D(event)));
    r.estimates = struct('preLogMean', preLog, 'eventLogMean', eventLog, 'censoredFraction', fraction, ...
        'floor', p.DispersionFloor, 'floorRationale', p.FloorRationale, 'rawDispersionResult', d);
    r = metrics.internal.finish(r, preLog-eventLog, 'preMinusEventLogDispersion');
end
