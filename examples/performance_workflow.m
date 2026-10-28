function run = performance_workflow(outputDirectory)
% PERFORMANCE_WORKFLOW Demonstrate the optimized framework on grouped counts.
%   run = performance_workflow(newDirectory) uses a deterministic synthetic
%   two-session, two-area fixture. Output contains full fitted records plus
%   execution/provenance/integrity sidecars. It supports the ordinary CPU path
%   without requiring Parallel Computing Toolbox or private R03 data.
%
%   The same fields can be placed in ignored custom/r03Config.m:
%     cfg.performance = struct('Prediction','optimized', ...
%         'PreparedFolds',true,'Density','bulk');
%     cfg.execution = struct('ExecutionMode','cohort', ...
%         'MaxWorkers',2,'MaxInFlight',2);
%   Then use buildNEobject_R03LesionStudy_revised with the normal input/audit.
%   Cohort mode requires process workers and sufficient estimated RAM.
%
%   See also execution.runJobs, performance.backends, run_scaling.
    if nargin < 1
        outputDirectory = tempname;
    end
    root = fileparts(fileparts(mfilename('fullpath')));
    previous = path;
    cleanup = onCleanup(@()path(previous));  %#ok<NASGU>
    addpath(root, fullfile(root, 'benchmarks'));
    [sessions, cfg] = syntheticFixture(2);
    cfg.performance = struct('Prediction', 'optimized', 'PreparedFolds', true, 'Density', 'bulk');
    audit = struct([]);
    plan = execution.planJobs(sessions, cfg, audit);
    run = execution.runJobs(plan, sessions, cfg, outputDirectory, struct('ExecutionMode', 'serial'), audit);
    disp(run.execution.integrity);
end
