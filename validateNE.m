function run = validateNE(NE, cfg, outDir)
% validateNE Run headless, resumable jobs over one session or an array.
%   run = validateNE(NE, cfg, outDir) prepares the sessions, freezes a job
%   plan and runs it on the serial or process scheduler. cfg.engine says
%   what a job is (execution.config):
%     a count callback (default execution.countModels): NE is NeuralEmbedding
%       objects, read with extract.fromNE, or normalized count sessions whose
%       counts already have cfg.binWidthMs and cfg.window; one job per
%       session and area, after explicit sampling (selectSessions,
%       splitSessions);
%     "epochs": NE is normalized sessions with trial and unit manifests and
%       events; one job per session, population and fitting epoch;
%     "taskStructure": NE is normalized sessions with trial and unit
%       manifests; one job per session, plus the task-structure CSV tables.
%   The original objects, fitted models, selections and caches are untouched.
%
%   Every job writes execution.record structs: run.results{s,k} holds the
%   records of job k of session s, run.jobs lists every job with its status
%   and error, run.validation is the outer-fold table of the cv records.
%   A new outDir is required unless cfg.execution.Resume is true. Resuming
%   verifies data, configuration, source and complete job artifact hashes,
%   reuses verified jobs and recomputes damaged ones after moving them aside.
%   It never sends NE handles to workers. Reporting and optional attachRun
%   are separate operations.
%
%   Example:
%       cfg = execution.config(struct('methods', "PCA", 'foldMode', 'random'));
%       run = validateNE(NE, cfg, fullfile(tempdir, 'my_validation'));
%       report = reporting.summarizeEmbeddingValidation(run);
%
%       cfg = execution.config(struct('engine', "epochs", ...
%           'engineOptions', struct('dimensions', 1:3)));
%       run = validateNE(sessions, cfg, fullfile(tempdir, 'my_epochs'));
%
%   See also extract.fromNE, execution.config, execution.options, attachRun.
    narginchk(3, 3);
    cfg = execution.config(cfg);
    assert((ischar(outDir) && isrow(outDir)) || (isstring(outDir) && isscalar(outDir) && ~ismissing(outDir)), ...
        'execution:Output', 'outDir must be one nonmissing folder path.');
    outDir = char(string(outDir));
    assert(~isempty(outDir) && ~isfile(outDir) && ...
        (~isfolder(outDir) || cfg.execution.Resume), ...
        'execution:Output', 'Choose a new output directory or an identical run with Resume=true.');
    engine = execution.internal.engine(cfg);
    [sessions, audit, cfg] = engine.prepare(NE, cfg);
    execution.internal.assertValues(sessions);
    plan = execution.planJobs(sessions, cfg, audit);
    run = execution.runJobs(plan, sessions, cfg, outDir, cfg.execution, audit);
end
