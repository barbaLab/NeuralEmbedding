function run = assembleRun(plan, sessions, cfg, audit, outDir, opts)
% ASSEMBLERUN Collect verified job records in plan order, with execution integrity.
%   run.results{s,a} is the cell of execution.record structs that job (session
%   s, area a) produced; run.jobs has one row per job (SessionIndex,
%   AreaIndex, Animal, Session, Phase, Area, Status, Error). run.validation
%   is the outer-fold table of every cv record.
    results = repmat({cell(0, 1)}, numel(sessions), max([plan.AreaIndex]));
    rows = {};
    integrity = execution.verifyRun(plan, outDir);
    jobError = strings(numel(plan), 1);
    for k = 1:numel(plan)
        job = plan(k);
        [records, ~, valid, ~, jobError(k)] = execution.readJob(job, outDir);
        if ~valid
            jobError(k) = string(integrity.Reason(k));
        end
        results{job.SessionIndex, job.AreaIndex} = records;
        view = execution.internal.jobView(records, struct('Animal', job.Animal, 'Session', job.Session, ...
            'Phase', job.Phase, 'Area', job.Area, 'Error', jobError(k)));
        if isstruct(view.validation)
            t = view.validation.summary;
            t = t(t.stage ~= "inner", :);  % outer-fold performance rows
            t.animal = repmat(string(job.Animal), height(t), 1);
            t.session = repmat(string(job.Session), height(t), 1);
            t.phase = repmat(string(job.Phase), height(t), 1);
            t.area = repmat(string(job.Area), height(t), 1);
            rows{end+1} = t;  %#ok<AGROW>
        end
        if opts.PreserveLegacyRun
            path = fullfile(outDir, sprintf('session%03d_area%02d.mat', job.SessionIndex, job.AreaIndex));
            execution.writeAtomic(path, struct('records', {records}, 'error', jobError(k)), true);
        end
    end
    jobs = table([plan.SessionIndex]', [plan.AreaIndex]', string({plan.Animal})', string({plan.Session})', ...
        string({plan.Phase})', string({plan.Area})', integrity.Status(1:numel(plan)), jobError, ...
        'VariableNames', {'SessionIndex', 'AreaIndex', 'Animal', 'Session', 'Phase', 'Area', 'Status', 'Error'});
    run = struct('config', cfg, 'selectionAudit', audit, 'codeManifest', execution.source(cfg), ...
        'results', {results}, 'jobs', jobs, 'validation', table(), 'scope', 'Embedding validation only; no animal-level biological inference');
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
    engine = execution.internal.engine(cfg);
    run = engine.assemble(run, plan, sessions, cfg, outDir);
    if opts.PreserveLegacyRun
        execution.writeAtomic(fullfile(outDir, 'run.mat'), struct('run', run), true);
    end
end
