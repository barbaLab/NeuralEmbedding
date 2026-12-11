function out = matchedSampling(inputs, metricNames, options)
% MATCHEDSAMPLING Matched trial/unit sensitivity distributions, not animal CIs.
% inputs: one or two canonical single-session inputs from the same animal.
% Required TargetTrialCounts/TargetUnitCounts explicitly define the grid.
% Scope='refit' refits every sampled population. Conditional scope supports
% trial sampling only. Replacement never changes OriginalTrialID.
%
%   CheckpointMode='legacy' retains the single-MAT CheckpointFile API.
%   CheckpointMode='incremental' requires CheckpointDirectory and publishes
%   each draw atomically, with an immutable data/config/source manifest and
%   digest sidecar. Resume verifies each draw; damaged bytes are quarantined.
%   BatchSize defaults to 8 and does not affect DrawID-seeded Threefry streams.
%   Changing the source/configuration requires a new checkpoint namespace.
%
%   Example:
%     p.CheckpointMode = 'incremental';
%     p.CheckpointDirectory = fullfile(localResults,'sampling');
%     p.BatchSize = 16;
%     out = metrics.matchedSampling({pre,post},'effectiveDimensionality',p);
%
%   The returned draws/summary stay complete. Resampling distributions describe
%   technical sensitivity; they do not create independent animal replicates.
%   See also metrics.internal.checkpointStore, metrics.subspaceStability.
    if nargin < 3
        options = struct();
    end
    p = struct('TargetTrialCounts', [], 'TargetUnitCounts', [], 'NResamples', 20, 'Seed', 1, ...
        'Scope', 'refit', 'Method', 'PCA', 'Dimension', 3, 'FitOptions', struct(), ...
        'MetricOptions', struct(), 'WithReplacement', false, 'UseParallel', false, ...
        'CheckpointFile', "", 'CheckpointMode', 'legacy', 'CheckpointDirectory', "", ...
        'BatchSize', 8, 'Resume', true, 'Mode', 'metrics', 'OutcomeQuotas', table());
    fields = fieldnames(options);
    assert(all(ismember(fields, fieldnames(p))), 'metrics:Options', 'Unknown matched-sampling option.');
    for j = 1:numel(fields)
        p.(fields{j}) = options.(fields{j});
    end
    for f = ["UseParallel", "Resume", "WithReplacement"]
        v = p.(f);
        assert((isnumeric(v) || islogical(v)) && isscalar(v) && ismember(v, [0 1]), 'metrics:Options', ...
            '%s must be scalar true/false.', f);
        p.(f) = logical(v);
    end
    assert(iscell(inputs) && ismember(numel(inputs), [1 2]), 'metrics:Input', ...
        'Supply one or two canonical inputs in a cell.');
    metricNames = string(metricNames);
    metricNames = metricNames(:);
    for name = metricNames'
        metrics.registry(name);
    end
    assert(ismember(string(p.Scope), ["refit", "conditionalOnSuppliedEmbedding"]), 'metrics:Options', ...
        'Unknown sampling scope.');
    assert(ismember(string(p.Mode), ["metrics", "subspaceStability"]), 'metrics:Options', ...
        'Unknown sampling mode.');
    p.CheckpointMode = validatestring(p.CheckpointMode, {'legacy', 'incremental'});
    validateattributes(p.BatchSize, {'numeric'}, {'scalar', 'positive', 'integer', 'finite'});
    if strcmp(p.CheckpointMode, 'incremental')
        assert(strlength(p.CheckpointDirectory) > 0 && strlength(p.CheckpointFile) == 0, ...
            'metrics:Options', 'Incremental mode requires CheckpointDirectory and no CheckpointFile.');
    else
        assert(strlength(p.CheckpointDirectory) == 0, 'metrics:Options', ...
            'Set CheckpointMode=incremental to use CheckpointDirectory.');
    end
    if p.UseParallel
        assert(license('test', 'Distrib_Computing_Toolbox'), 'metrics:Parallel', ...
            'Parallel Computing Toolbox required.');
        assert(isempty(getCurrentTask()), 'metrics:NestedParallel', 'Disable UseParallel inside a cohort worker.');
    end
    validateattributes(p.NResamples, {'numeric'}, {'scalar', 'positive', 'integer'});
    validateattributes(p.TargetTrialCounts, {'numeric'}, {'vector', 'positive', 'integer', 'nonempty'});
    validateattributes(p.TargetUnitCounts, {'numeric'}, {'vector', 'positive', 'integer', 'nonempty'});
    validateattributes(p.Seed, {'numeric'}, {'scalar', 'nonnegative', 'integer'});
    for j = 1:numel(inputs)
        inputs{j} = metrics.internal.validateInput(inputs{j});
        tr = inputs{j}.trials;
        assert(numel(unique(string({tr.AnimalID}))) == 1 && numel(unique(string({tr.SessionID}))) == 1 && ...
            numel(unique(string({tr.ConditionID}))) == 1, 'metrics:Population', 'Select one animal, session and condition per input.');
        assert(numel(unique(string({tr.OriginalTrialID}))) == numel(tr), 'metrics:IDs', ...
            'Runner source must contain one copy per original trial.');
        if strcmp(p.Scope, 'refit')
            assert(isfield(inputs{j}, 'rawCounts'), 'metrics:Unsupported', 'Refit requires raw counts.');
        end
    end
    if numel(inputs) == 2
        assert(inputs{1}.trials(1).AnimalID == inputs{2}.trials(1).AnimalID, 'metrics:UnitMapping', ...
            'Matched populations must belong to the same animal.');
        assert(all(cellfun(@(x)isfield(x.metadata, 'unitMatchingValidated') && x.metadata.unitMatchingValidated, inputs)), ...
            'metrics:UnitMapping', 'Both inputs must explicitly attest validated unit matching.');
    end
    common = sort(string(inputs{1}.unitIDs(:)));
    if numel(inputs) == 2
        common = intersect(common, string(inputs{2}.unitIDs(:)), 'stable');
    end
    assert(all(p.TargetUnitCounts <= numel(common)), 'metrics:Insufficient', ...
        'Requested unit count exceeds matched population.');
    if strcmp(p.Scope, 'conditionalOnSuppliedEmbedding')
        assert(all(p.TargetUnitCounts == numel(common)) && all(cellfun(@(x)numel(x.unitIDs) == numel(common), inputs)), ...
            'metrics:Unsupported', 'Changing the unit population requires a refit.');
    end
    if strcmp(p.Mode, 'subspaceStability')
        assert(numel(inputs) == 2 && strcmp(p.Scope, 'refit') && ~p.WithReplacement, ...
            'metrics:Options', 'Stability requires two sessions, refits and disjoint halves without replacement.');
    end
    requiredMultiplier = 1+strcmp(p.Mode, 'subspaceStability');
    if ~isempty(p.OutcomeQuotas)
        quotas = p.OutcomeQuotas;
        assert(istable(quotas) && all(ismember({'Outcome', 'NTrials'}, quotas.Properties.VariableNames)), ...
            'metrics:Options', 'OutcomeQuotas must contain Outcome and NTrials columns.');
        validateattributes(quotas.NTrials, {'numeric'}, {'vector', 'integer', 'positive'});
        assert(numel(unique(string(quotas.Outcome))) == height(quotas) && all(p.TargetTrialCounts == sum(quotas.NTrials)), ...
            'metrics:Options', 'Explicit outcome quotas must sum to each requested trial count.');
        for j = 1:numel(inputs)
            labels = string({inputs{j}.trials.Outcome});
            for k = 1:height(quotas)
                needed = requiredMultiplier*quotas.NTrials(k);
                if p.WithReplacement
                    needed = 1;
                end
                assert(sum(labels == string(quotas.Outcome(k))) >= needed, 'metrics:Insufficient', ...
                    'Insufficient trials in an explicitly requested outcome stratum.');
            end
        end
    end
    if ~p.WithReplacement
        assert(all(cellfun(@(x)numel(x.trials) >= requiredMultiplier*max(p.TargetTrialCounts), inputs)), ...
            'metrics:Insufficient', 'Insufficient distinct trials for the requested draw/halves.');
    end
    [U, T, R] = ndgrid(p.TargetUnitCounts, p.TargetTrialCounts, 1:p.NResamples);
    grid = table((1:numel(U))', U(:), T(:), R(:), 'VariableNames', {'DrawID', 'NUnits', 'NTrials', 'Repeat'});
    keyOptions = rmfield(p, {'UseParallel', 'CheckpointFile', 'CheckpointMode', 'CheckpointDirectory', ...
        'BatchSize', 'Resume'});
    revision = performance.sourceRevision();
    key = performance.hash({inputs, metricNames, keyOptions, revision, metrics.registry()}, ...
        FieldOrder="asGiven");
    out = struct('schemaVersion', 1, 'CacheKey', key, 'parameters', p, 'metricNames', metricNames, ...
        'drawGrid', grid, 'draws', {cell(height(grid), 1)}, 'summary', table(), ...
        'uncertaintyRole', 'technical sampling sensitivity; not an animal-level confidence interval', ...
        'evaluationScope', p.Scope, 'sourceRevision', revision, ...
        'sourceDataHashes', string(cellfun(@(x)performance.hash(x, FieldOrder="asGiven"), inputs, ...
            'UniformOutput', false)));
    if p.Resume && strlength(p.CheckpointFile) > 0 && isfile(p.CheckpointFile)
        saved = load(p.CheckpointFile, 'out');
        assert(saved.out.CacheKey == key, 'metrics:Checkpoint', 'Checkpoint input/configuration mismatch.');
        out = saved.out;
    end
    if strcmp(p.CheckpointMode, 'incremental')
        [out.draws, resumeAudit] = metrics.internal.checkpointStore('open', char(p.CheckpointDirectory), ...
            out, p.Resume);
        out.checkpointAudit = resumeAudit;
    end
    pending = find(cellfun(@isempty, out.draws));
    % Batch checkpointing bounds lost work and avoids workers writing one file.
    for first = 1:p.BatchSize:numel(pending)
        ids = pending(first:min(first+p.BatchSize-1, numel(pending)));
        batch = cell(numel(ids), 1);
        if p.UseParallel
            parfor b = 1:numel(ids)
                batch{b} = draw(inputs, common, grid(ids(b), :), metricNames, p);
                if strcmp(p.CheckpointMode, 'incremental')
                    metrics.internal.checkpointStore('write', char(p.CheckpointDirectory), batch{b}, key);
                end
            end
        else
            for b = 1:numel(ids)
                batch{b} = draw(inputs, common, grid(ids(b), :), metricNames, p);
                if strcmp(p.CheckpointMode, 'incremental')
                    metrics.internal.checkpointStore('write', char(p.CheckpointDirectory), batch{b}, key);
                end
            end
        end
        out.draws(ids) = batch;
        if strcmp(p.CheckpointMode, 'incremental')
            metrics.internal.checkpointStore('index', char(p.CheckpointDirectory), sum(~cellfun(@isempty, ...
                out.draws)), ids);
        end
        if strlength(p.CheckpointFile) > 0
            checkpoint = char(p.CheckpointFile);
            folder = fileparts(checkpoint);
            if ~isempty(folder) && ~isfolder(folder)
                mkdir(folder);
            end
            temporary = [checkpoint '.partial'];
            save(temporary, 'out', '-v7.3');
            movefile(temporary, checkpoint, 'f');
        end
    end
    tables = cellfun(@(x)x.summary, out.draws, 'UniformOutput', false);
    out.summary = vertcat(tables{:});
    out.counts = struct('requestedDraws', height(grid), 'completedDraws', numel(out.draws), ...
        'successfulDraws', sum(cellfun(@(x)x.status == "ok", out.draws)));
    if strcmp(p.CheckpointMode, 'incremental')
        metrics.internal.checkpointStore('summary', char(p.CheckpointDirectory), out);
    end
    if strlength(p.CheckpointFile) > 0
        temporary = [char(p.CheckpointFile) '.partial'];
        save(temporary, 'out', '-v7.3');
        movefile(temporary, p.CheckpointFile, 'f');
    end
end
function d = draw(inputs, common, g, names, p)
    stream = RandStream('Threefry', 'Seed', p.Seed);
    stream.Substream = g.DrawID;
    unitIDs = common(randperm(stream, numel(common), g.NUnits));
    d = struct('DrawID', g.DrawID, 'status', "ok", 'unitIDs', unitIDs, 'trialManifests', {{}}, ...
        'results', {{}}, 'summary', table(), 'error', "", 'seed', p.Seed, 'substream', g.DrawID);
    try
        selected = cell(numel(inputs), 1+strcmp(p.Mode, 'subspaceStability'));
        for j = 1:numel(inputs)
            in = inputs{j};
            [~, order] = sort(string({in.trials.OriginalTrialID}));
            if isempty(p.OutcomeQuotas)
                ix = sample(order, g.NTrials*size(selected, 2), p.WithReplacement, stream);
            else
                ix = zeros(g.NTrials, size(selected, 2));
                offset = 0;
                for stratum = 1:height(p.OutcomeQuotas)
                    number = p.OutcomeQuotas.NTrials(stratum);
                    eligible = order(string({in.trials(order).Outcome}) == string(p.OutcomeQuotas.Outcome(stratum)));
                    pick = sample(eligible, number*size(selected, 2), p.WithReplacement, stream);
                    ix(offset+(1:number), :) = reshape(pick, number, []);
                    offset = offset+number;
                end
                ix = ix(:);
            end
            if size(selected, 2) == 2
                assert(isempty(intersect(string({in.trials(ix(1:g.NTrials)).GroupID}), ...
                    string({in.trials(ix(g.NTrials+1:end)).GroupID}))), ...
                    'metrics:Insufficient', 'Dependence groups overlap split halves; use independent acquisition groups.');
            end
            [~, units] = ismember(unitIDs, string(in.unitIDs));
            for half = 1:size(selected, 2)
                subset = ix((half-1)*g.NTrials+(1:g.NTrials));
                manifest = metrics.internal.idTable(in, subset(:));
                manifest.CopyIndex = (1:height(manifest))';
                d.trialManifests{j, half} = manifest;
                if strcmp(p.Scope, 'refit')
                    selected{j, half} = refit(in, subset, units, p, p.Seed+g.DrawID);
                else
                    z = metrics.internal.subset(in, subset);
                    for t = 1:numel(z.trials)
                        z.trials(t).TrialID = z.trials(t).TrialID+"_copy"+string(t);
                    end
                    selected{j, half} = z;
                end
            end
        end
        if strcmp(p.Mode, 'subspaceStability')
            pairs = [1 1 1 2;2 1 2 2;1 1 2 1];
            labels = ["preSplit", "postSplit", "prePost"];
            for k = 1:3
                a = selected{pairs(k, 1), pairs(k, 2)};
                b = selected{pairs(k, 3), pairs(k, 4)};
                q = metrics.evaluate(a, 'subspaceAlignment', 'Comparison', b);
                d.results{k} = q; d.summary = [d.summary; row(q, labels(k), g, NaN)];  %#ok<AGROW>
            end
        else
            for k = 1:numel(names)
                opts = struct();
                if isfield(p.MetricOptions, names(k))
                    opts = p.MetricOptions.(names(k));
                end
                values = nan(numel(inputs), 1);
                for j = 1:numel(inputs)
                    q = metrics.evaluate(selected{j}, names(k), opts);
                    d.results{k, j} = q;
                    values(j) = q.value;
                    d.summary = [d.summary;row(q, "input"+j, g, NaN)];  %#ok<AGROW>
                end
                if numel(inputs) == 2
                    q = d.results{k, 1};
                    q.value = values(2)-values(1);
                    q.valid = isfinite(q.value);
                    q.status = "insufficientData";
                    if q.valid
                        q.status = "ok";
                    end
                    d.summary = [d.summary;row(q, "pairedDifference_input2Minus1", g, q.value)];  %#ok<AGROW>
                end
            end
        end
        if any(~d.summary.Valid)
            d.status = "partial";
        end
    catch ex
        d.status = "failed";
        d.error = string(ex.identifier)+": "+string(ex.message);
        d.summary = table(g.DrawID, g.NUnits, g.NTrials, "drawFailure", "all", NaN, false, "failed", NaN, ...
            'VariableNames', {'DrawID', 'NUnits', 'NTrials', 'Metric', 'Comparison', 'Value', 'Valid', ...
                'Status', 'PairedDifference'});
    end
    % Every draw-summary row retains the biological populations, even on failure.
    d.summary.AnimalID = repmat(inputs{1}.trials(1).AnimalID, height(d.summary), 1);
    sessions = string(cellfun(@(x)x.trials(1).SessionID, inputs, 'UniformOutput', false));
    phases = string(cellfun(@(x)x.trials(1).Phase, inputs, 'UniformOutput', false));
    areas = string(cellfun(@(x)x.metadata.Area, inputs, 'UniformOutput', false));
    conditions = string(cellfun(@(x)x.trials(1).ConditionID, inputs, 'UniformOutput', false));
    d.summary.SessionID = repmat(join(sessions(:), "|"), height(d.summary), 1);
    d.summary.Phase = repmat(join(phases(:), "|"), height(d.summary), 1);
    d.summary.Area = repmat(join(areas(:), "|"), height(d.summary), 1);
    d.summary.ConditionID = repmat(join(conditions(:), "|"), height(d.summary), 1);
    d.summary.EvaluationScope = repmat(string(p.Scope), height(d.summary), 1);
end
function t = row(q, label, g, diff)
    t = table(g.DrawID, g.NUnits, g.NTrials, q.name, label, q.value, q.valid, q.status, diff, ...
        'VariableNames', {'DrawID', 'NUnits', 'NTrials', 'Metric', 'Comparison', 'Value', 'Valid', ...
            'Status', 'PairedDifference'});
end
function ix = sample(order, n, replacement, stream)
    if replacement
        ix = order(randi(stream, numel(order), n, 1));
    else
        ix = order(randperm(stream, numel(order), n));
    end
    ix = ix(:);
end

function out = refit(in, trialIndex, unitIndex, p, drawSeed)
% refit Refit the observation model; never approximate unit removal in Z.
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
