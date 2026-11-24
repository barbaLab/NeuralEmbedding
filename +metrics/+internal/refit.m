function out = refit(in, trialIndex, unitIndex, p, drawSeed)
% REFIT Refit the observation model; never approximate unit removal in Z.
    out = metrics.internal.subset(in, trialIndex);
    out.unitIDs = in.unitIDs(unitIndex);
    out.rawCounts = cellfun(@(x)x(unitIndex, :), out.rawCounts, 'UniformOutput', false);
    for j = 1:numel(out.trials)
        out.trials(j).TrialID = out.trials(j).TrialID+"_copy"+string(j);
    end
    fp = p.FitOptions;
    fp.unitIds = out.unitIDs;
    fp.dimension = p.Dimension;
    fp.seed = drawSeed;
    dt = diff(out.trials(1).timeSeconds);
    fp.binWidthMs = median(dt)*1000;
    assert(all(abs(dt-median(dt)) < 1e-8*median(dt)), 'metrics:Time', 'Refit requires regular count bins.');
    assert(all(arrayfun(@(x)all(x.valid), out.trials)), 'metrics:Unsupported', ...
        'Refit requires complete count observations.');
    model = embedding.fit(out.rawCounts, p.Method, fp);
    acceptance = embedding.fitAcceptance(model);
    assert(acceptance.accepted, 'metrics:Insufficient', 'Resample fit rejected: %s.', acceptance.reason);
    assert(all(model.unitMask), 'metrics:Insufficient', ...
        'Training filter removed requested matched units; resample cannot retain common features.');
    z = embedding.infer(model, out.rawCounts, [], out.unitIDs);
    for j = 1:numel(out.trials)
        out.trials(j).Z = z.latent{j}';
    end
    out.model = model;
    out.fitTrialIDs = string({out.trials.TrialID})';
    out.preprocessing = model.options;
    out.coordinates = struct('name', 'orthonormalObservation', 'units', [model.options.transform ' count analysis units'], ...
        'causal', false, 'supervision', 'unsupervised', 'observationTransform', model.options.transform);
    if isfield(out, 'observations')
        out = rmfield(out, 'observations');
    end
end
