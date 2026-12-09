function run = assembleRun(plan, sessions, cfg, audit, outDir, opts)
% ASSEMBLERUN Deterministic legacy fields plus explicit execution integrity.
    results = cell(numel(sessions), numel(cfg.areas));
    rows = {};
    integrity = execution.verifyRun(plan, outDir);
    for k = 1:numel(plan)
        job = plan(k);
        [record, ~, valid] = execution.readJob(job, outDir);
        if ~valid
            record = struct('animal', job.Animal, 'session', job.Session, 'phase', job.Phase, 'area', job.Area, ...
                'models', struct(), 'validation', [], 'parallelAnalysis', [], 'participationRatio', NaN, ...
                'error', char(integrity.Reason(k)));
        end
        results{job.SessionIndex, job.AreaIndex} = record;
        if isstruct(record.validation) && isfield(record.validation, 'summary')
            t = record.validation.summary;
            t = t(t.stage ~= "inner", :);  % outer-fold performance rows
            t.animal = repmat(string(job.Animal), height(t), 1);
            t.session = repmat(string(job.Session), height(t), 1);
            t.phase = repmat(string(job.Phase), height(t), 1);
            t.area = repmat(string(job.Area), height(t), 1);
            rows{end+1} = t;  %#ok<AGROW>
        end
        if opts.PreserveLegacyRun
            path = fullfile(outDir, sprintf('session%03d_area%02d.mat', job.SessionIndex, job.AreaIndex));
            execution.writeAtomic(path, struct('record', record), true);
        end
    end
    run = struct('config', cfg, 'selectionAudit', audit, 'codeManifest', execution.source(cfg), ...
        'results', {results}, 'validation', table(), 'scope', 'Embedding validation only; no animal-level biological inference');
    run.inputCaveats = strings(0, 1);
    if isfield(sessions, 'validationCaveat')
        run.inputCaveats = unique(string({sessions.validationCaveat}))';
        run.inputCaveats = run.inputCaveats(strlength(run.inputCaveats) > 0);
    end
    if ~isempty(run.inputCaveats)
        warning('embedding:InputCaveat', '%s', strjoin(run.inputCaveats, ' '));
    end
    if ~isempty(rows)
        run.validation = vertcat(rows{:});
        writetable(run.validation, fullfile(outDir, 'validation.csv'));
    end
    run.execution = struct('schemaVersion', 1, 'status', 'complete', 'integrity', integrity, 'options', opts);
    if ~all(integrity.Verified & integrity.Status == "complete")
        run.execution.status = 'partial';
    end
    writetable(integrity, fullfile(outDir, 'integrity_report.csv'));
    if opts.PreserveLegacyRun
        execution.writeAtomic(fullfile(outDir, 'run.mat'), struct('run', run), true);
    end
end
