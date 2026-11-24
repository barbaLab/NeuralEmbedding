function summary = runGPFARealSmoke(sourceFile, outputDir)
% RUNGPFAREALSMOKE Read-only small subset of an existing NE_ MAT archive.
%   This is an integration check, not a biological analysis or fit acceptance.
%   Source selection, binning and subset indices are recorded explicitly.
    if ~isfolder(outputDir)
        mkdir(outputDir);
    end
    source = load(sourceFile, 'NE_');
    original = source.NE_(1);
    before = performance.hash(original.D);
    s = extract.fromNE(original, struct('binWidthMs', 20));
    trialIdx = 1:min(6, numel(s.counts));
    binIdx = 1:50;
    selected = cellfun(@(x)x(:, binIdx), s.counts(trialIdx), 'UniformOutput', false);
    active = find(var(cat(2, selected{:}), 1, 2) > 0);
    unitIdx = active(1:min(18, numel(active)));
    counts = cellfun(@(x)x(unitIdx, :), selected, 'UniformOutput', false);
    time = cellfun(@(x)x(binIdx), s.time(trialIdx), 'UniformOutput', false);
    p = embedding.options(struct('dimension', 3, 'binWidthMs', 20, ...
        'maxIterations', 100, 'seed', 17, 'tolerance', 1e-4, ...
        'gpfaBackend', struct('device', 'cpu')));
    methods = ["GPFA_BLOCKINV", "GPFA_MGPLVM", "GPFA_FREQUENCY"];
    oldVisibility = get(groot, 'DefaultFigureVisible');
    cleanup = onCleanup(@()set(groot, 'DefaultFigureVisible', oldVisibility));
    set(groot, 'DefaultFigureVisible', 'off');
    records = struct([]);
    for ii = 1:numel(methods)
        obj = NeuralEmbedding(counts, time=time, unitIds=s.unitIds(unitIdx), ...
            trialIds=s.trialIds(trialIdx), animal=string(s.animal), session=string(s.session), fitOptions=p);
        timer = tic;
        E = obj.findEmbedding(methods(ii));
        elapsed = toc(timer);
        assert(all(cellfun(@(x)isequal(size(x), [3 50]) && all(isfinite(x), 'all'), E)));
        [metric, valid] = obj.computeMetrics('trajectoryLength');
        models = obj.Model;
        acceptance = embedding.fitAcceptance(models{1});
        assert(valid == acceptance.accepted, 'validation:Metric', 'Real-data fit acceptance was not enforced.');
        if ~acceptance.accepted
            assert(metric.status == "fitRejected" && isnan(metric.value), 'validation:Metric', ...
                'Rejected real-data fits must not produce a usable metric.');
        end
        obj.plot3(3);
        fig = gcf;
        exportgraphics(fig, fullfile(outputDir, methods(ii)+"-trajectories.png"), 'Resolution', 120);
        close(fig);
        file = fullfile(outputDir, methods(ii)+"-object.mat");
        save(file, 'obj', 'metric', '-v7');
        saved = load(file);
        assert(isequal(saved.obj.E, obj.E), 'validation:Save', 'Object trajectory save/load changed values.');
        replay = saved.obj.findEmbedding(methods(ii), true);
        assert(max(abs(cat(2, replay{:})-cat(2, E{:})), [], 'all') < 1e-8);
        models = obj.Model;
        records(ii).method = methods(ii);
        records(ii).wallSeconds = elapsed;
        records(ii).converged = models{1}.fitDiagnostics.converged;
        records(ii).fitAccepted = acceptance.accepted;
        records(ii).acceptanceReason = acceptance.reason;
        records(ii).status = string(models{1}.fitDiagnostics.status);
        records(ii).metricValid = valid;
        records(ii).finiteLatents = true;
        records(ii).savedObjectReplay = true;
    end
    assert(strcmp(performance.hash(original.D), before), 'validation:Source', 'Source counts changed.');
    summary = struct('sourceFile', sourceFile, 'sourceCountsHash', before, ...
        'sourceObjectIndex', 1, 'animal', string(s.animal), 'session', string(s.session), ...
        'trialIndices', trialIdx, 'unitIndices', unitIdx, 'binIndices', binIdx, ...
        'binWidthMs', 20, 'unitSelection', 'first up to 18 nonconstant units in source order', ...
        'trialIDs', s.trialIds(trialIdx), 'unitIDs', s.unitIds(unitIdx), ...
        'options', p, 'records', records, 'interpretation', 'software smoke only; no biological inference');
    save(fullfile(outputDir, 'real-smoke-summary.mat'), 'summary');
    fid = fopen(fullfile(outputDir, 'real-smoke-summary.json'), 'w');
    fileCleanup = onCleanup(@()fclose(fid));
    fprintf(fid, '%s\n', jsonencode(summary, 'PrettyPrint', true));
    disp(struct2table(records));
end

