function report = verifyRun(plan, outDir)
% VERIFYRUN Complete inventory in plan order, including missing and corrupt jobs.
    id = string({plan.JobID})';
    assert(numel(unique(id)) == numel(id), 'execution:DuplicateJob', 'Duplicate job identifiers.');
    valid = false(numel(plan), 1);
    status = repmat("missing", numel(plan), 1);
    reason = strings(numel(plan), 1);
    for j = 1:numel(plan)
        [~, s, valid(j), reason(j)] = execution.readJob(plan(j), outDir);
        if valid(j)
            status(j) = string(s.Status);
        end
    end
    report = table(id, valid, status, reason, 'VariableNames', {'JobID', 'Verified', 'Status', 'Reason'});
    folders = dir(fullfile(outDir, 'jobs'));
    folders = folders([folders.isdir]);
    names = string({folders.name});
    extra = names(~ismember(names, [".", "..", id']) & ~contains(names, '_invalid_'));
    for name = extra
        report = [report;table(name, false, "unexpected", "Unplanned job directory", ...
            'VariableNames', report.Properties.VariableNames)];  %#ok<AGROW>
    end
end
