function report(outputDirectory)
% REPORT Render only previously saved benchmark outputs; never rerun inference.
    s = load(fullfile(outputDirectory, 'results.mat'), 'report');
    r = s.report;
    f = fopen(fullfile(outputDirectory, 'report.md'), 'w');
    assert(f >= 0, 'performance:Output', 'Cannot write report.');
    c = onCleanup(@()fclose(f));  %#ok<NASGU>
    fprintf(f, '# NeuralEmbedding benchmark\n\nFixture: `%s`\n\n', r.runManifest.fixtureId);
    fprintf(f, 'Mode: %s; workers: %d; repetitions: %d.\n\n', r.options.Mode, r.options.Workers, ...
        r.options.Repetitions);
    fprintf(f, 'Median wall time: %.6g s; range: %.6g–%.6g s; p90: %.6g s.\n\n', ...
        median(r.jobs.Seconds), min(r.jobs.Seconds), max(r.jobs.Seconds), prctile(r.jobs.Seconds, 90));
    fprintf(f, 'Repetitions passing execution/parity checks: %d/%d. Peak worker RAM: not measured.\n\n', ...
        sum(r.jobs.Passed), height(r.jobs));
    if ismember('ScientificFailedJobs', r.jobs.Properties.VariableNames)
        fprintf(f, 'Scientific failed jobs per repetition: %s (NaN means unknown output schema).\n\n', ...
            mat2str(r.jobs.ScientificFailedJobs'));
    end
    fprintf(f, 'Process-lifetime peak working set is environment metadata, not a per-job allocation measurement.\n\n');
    fprintf(f, 'Stage times are inclusive: nested stages must not be added to estimate total runtime.\n');
end
