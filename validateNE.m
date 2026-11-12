function run = validateNE(NE, cfg, outDir)
% validateNE Validate one session or an array through headless area jobs.
%   run = validateNE(NE, cfg, outDir) extracts raw count data with
%   extract.fromNE, records explicit sampling, freezes a job plan and calls
%   the existing serial/process scheduler. NE can also be normalized session
%   structs; those counts must already have cfg.binWidthMs and cfg.window.
%   The original objects, fitted models, selections and caches are untouched.
%
%   cfg uses execution.config. Explicit fold policy/registries are required.
%   A new outDir is required unless cfg.execution.Resume is true. Resuming
%   verifies data, configuration, source and complete job artifact hashes.
%   The coordinator returns complete CV/final-fit records, diagnostics,
%   selection audit and execution status. It never sends NE handles to workers.
%   Reporting and optional attachRun are separate operations.
%
%   Example:
%       cfg = execution.config(struct('methods', "PCA", 'foldMode', 'random'));
%       run = validateNE(NE, cfg, fullfile(tempdir, 'my_validation'));
%       report = reporting.summarizeEmbeddingValidation(run);
%
%   See also extract.fromNE, execution.config, attachRun.
    narginchk(3, 3);
    cfg = execution.config(cfg);
    assert((ischar(outDir) && isrow(outDir)) || (isstring(outDir) && isscalar(outDir) && ~ismissing(outDir)), ...
        'execution:Output', 'outDir must be one nonmissing folder path.');
    outDir = char(string(outDir));
    assert(~isempty(outDir) && ~isfile(outDir) && ...
        (~isfolder(outDir) || cfg.execution.Resume), ...
        'execution:Output', 'Choose a new output directory or an identical run with Resume=true.');
    if isa(NE, 'NeuralEmbedding') || iscell(NE)
        sessions = extract.fromNE(NE, struct('binWidthMs', cfg.binWidthMs, ...
            'window', cfg.window, 'animals', cfg.animals));
    else
        assert(isstruct(NE), 'execution:Input', 'Supply NeuralEmbedding objects or normalized sessions.');
        assert(isempty(cfg.window), 'execution:Window', ...
            'Normalized sessions already carry their time window; set cfg.window=[] before validation.');
        sessions = NE;
    end
    [sessions, audit] = execution.selectSessions(sessions, cfg);
    sessions = execution.splitSessions(sessions, cfg);
    if isempty(cfg.areas)
        cfg.areas = unique(vertcat(sessions.area), 'stable')';
    end
    execution.internal.assertValues(sessions);
    plan = execution.planJobs(sessions, cfg, audit);
    run = execution.runJobs(plan, sessions, cfg, outDir, cfg.execution, audit);
end
