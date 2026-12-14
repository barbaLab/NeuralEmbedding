function p = options(p, section)
% OPTIONS Strict execution options, one section per concern.
%   p = execution.options(p) validates validateNE run options: one explicit
%   parallel layer, bounded process workers and immutable jobs.
%   p = execution.options(p, "epoch") validates the engineOptions of the
%   validateNE engine "epochs": independent fitting, inference and
%   evaluation contexts. Its defaults are exploratory candidates, not
%   locked study endpoints.
%   p = execution.options(p, "taskStructure") validates the engineOptions of
%   the validateNE engine "taskStructure" (see docs/task_structure.md).
%   p = execution.options(p, "gpfa") validates the process scheduling layer
%   of execution.runGPFATasks (execution.fitGPFABatch, embedding.crossValidate).
%
%   GPFA SCHEDULING (section "gpfa"):
%       GPUDevices are zero-based visible CUDA ordinals, not MATLAB gpuDevice
%       IDs. MaxFitsPerGPU=1 serializes work on each GPU within this
%       coordinator. Values >1 explicitly permit sharing; they do not reserve
%       VRAM or other processes.
%
%   USAGE:
%       p = execution.options();
%       cfg = execution.options(struct('methods', "FA"), "epoch");
%       task = execution.options(struct('Profile', 'task_structure'), "taskStructure");
%       tasks = execution.options(struct('ExecutionMode', 'cohort'), "gpfa");
    if nargin < 1
        p = struct();
    end
    if nargin == 2
        switch string(section)
            case "epoch"
                p = epochSection(p);
            case "taskStructure"
                p = taskStructureSection(p);
            case "gpfa"
                p = gpfaSection(p);
            otherwise
                error('execution:Options', 'Unknown options section.');
        end
        return
    end
    d = struct('ExecutionMode', 'serial', 'MaxWorkers', 2, 'MaxInFlight', 2, ...
        'MaxEstimatedRAMFraction', 0.6, 'AvailableRAMBytes', [], ...
        'Resume', false, 'ForceRecompute', false, 'OnError', 'record', 'Profile', false, 'PreserveLegacyRun', true);
    assert(isstruct(p) && isscalar(p) && isempty(setdiff(fieldnames(p), fieldnames(d))), ...
        'execution:Options', 'Unknown execution option or invalid struct.');
    for f = string(fieldnames(d))'
        if ~isfield(p, f)
            p.(f) = d.(f);
        end
    end
    p.ExecutionMode = validatestring(p.ExecutionMode, {'serial', 'cohort', 'inner'});
    p.OnError = validatestring(p.OnError, {'record', 'stop'});
    for f = ["MaxWorkers", "MaxInFlight"]
        validateattributes(p.(f), {'numeric'}, {'scalar', 'finite', 'integer', 'positive'});
    end
    assert(p.MaxInFlight <= p.MaxWorkers, 'execution:Options', 'MaxInFlight must not exceed MaxWorkers.');
    validateattributes(p.MaxEstimatedRAMFraction, {'numeric'}, {'scalar', 'positive', '<=', 1, 'finite'});
    if ~isempty(p.AvailableRAMBytes)
        validateattributes(p.AvailableRAMBytes, {'numeric'}, {'scalar', 'positive', 'finite'});
    end
    for f = ["Resume", "ForceRecompute", "Profile", "PreserveLegacyRun"]
        validateattributes(p.(f), {'logical'}, {'scalar'});
    end
    assert(~(p.Resume && p.ForceRecompute), 'execution:Options', ...
        'Resume and ForceRecompute are mutually exclusive.');
end

function o = taskStructureSection(o)
% taskStructureSection Validate and complete the "taskStructure" engine options.
%   Profile: audit_only (alignment, provenance and registry), validation_smoke
%   (the first MaxSmokeSessions sessions) or task_structure (all sessions).
%   CV and Task configure embedding.splitRegistry and metrics.taskReliability;
%   JointControls, CountRepeats and EventShifts set the count and null controls.
    d = struct('Profile', 'audit_only', 'AllowProvisional', false, 'MaxSmokeSessions', 2, ...
        'CV', struct('OuterFolds', 3, 'InnerFolds', 3, 'Seed', 1), ...
        'Task', struct(), 'JointControls', ["equalCount", ...
            "trainingAreaBalance"], 'CountRepeats', 8, 'EventShifts', 0);
    assert(isstruct(o) && isscalar(o) && isempty(setdiff(fieldnames(o), fieldnames(d))), ...
        'execution:TaskOptions', 'Unknown task execution option.');
    for f = string(fieldnames(d))'
        if ~isfield(o, f)
            o.(f) = d.(f);
        end
    end
    o.Profile = validatestring(o.Profile, {'audit_only', 'validation_smoke', 'task_structure'});
    for f = ["MaxSmokeSessions", "CountRepeats"]
        validateattributes(o.(f), {'numeric'}, {'scalar', 'integer', 'positive'});
    end
    validateattributes(o.EventShifts, {'numeric'}, {'scalar', 'integer', 'nonnegative'});
    assert(all(ismember(string(o.JointControls), ["equalCount", "trainingAreaBalance"])), ...
        'execution:TaskOptions', 'Unknown joint control.');
    assert(isfield(o.CV, 'Seed'), 'execution:TaskOptions', 'Declare a shared CV seed.');
end

function cfg = epochSection(cfg)
% epochSection Validate and complete the "epochs" engine options.
    full = struct('name', 'fullTrial', 'referenceEvent', '', 'windowSec', []);
    movement = struct('name', 'movement', 'referenceEvent', 'grasp', 'windowSec', [-.25 .25]);
    pre = struct('name', 'preReach', 'referenceEvent', 'reachOnset', 'windowSec', [-.5 0]);
    d = struct('populations', "auto", 'methods', "PCA", ...
        'fitEpochs', [full movement pre], 'inferenceEpoch', full, ...
        'metricEpochs', [pre movement full], 'dimensions', [1 2 3], ...
        'fitOptions', struct(), 'cv', struct('Mode', 'stratifiedOutcomeGroup', ...
        'OuterFolds', 3, 'InnerFolds', 3, 'Seed', 20261029, 'OutcomeFallback', 'blocked'), ...
        'missingWindow', 'exclude', 'condition', 'all', 'saveTrajectories', true, 'unitCountMode', 'natural', 'unitCountSeed', 1);
    assert(isempty(setdiff(fieldnames(cfg), fieldnames(d))), 'execution:EpochOptions', 'Unknown option.');
    for f = string(fieldnames(d))'
        if ~isfield(cfg, f)
            cfg.(f) = d.(f);
        end
    end
    for f = string(fieldnames(d.cv))'
        if ~isfield(cfg.cv, f)
            cfg.cv.(f) = d.cv.(f);
        end
    end
    assert(validPopulations(cfg.populations), 'execution:EpochOptions', ...
        'populations must be area labels, "all", "auto" or structs with fields name and areas.');
    cfg.unitCountMode = validatestring(cfg.unitCountMode, {'natural', 'equalCount'});
    validateattributes(cfg.unitCountSeed, {'numeric'}, {'scalar', 'integer', 'nonnegative'});
    cfg.fitOptions = embedding.options(cfg.fitOptions);
    assert(cfg.fitOptions.smoothWidthMs == 0, 'execution:EpochSmoothing', ...
        'Epoch comparisons require zero presmoothing to prevent cross-boundary contamination.');
    cfg.condition = validatestring(cfg.condition, {'all', 'Success', 'Failure'});
    cfg.missingWindow = validatestring(cfg.missingWindow, {'exclude', 'error'});
    assert(all(ismember(string(cfg.methods), ["PCA", "FA", "GPFA"])), ...
        'execution:EpochMethod', 'Unsupported method.');
end

function ok = validPopulations(populations)
% validPopulations True for strings, a struct array with name and areas, or a cell mixing both.
    if isstruct(populations)
        ok = all(isfield(populations, {'name', 'areas'}));
    elseif iscell(populations)
        ok = all(cellfun(@validPopulations, populations));
    else
        ok = (isstring(populations) || ischar(populations)) && all(strlength(string(populations)) > 0, 'all');
    end
end

function p = gpfaSection(p)
% gpfaSection Validate and complete the GPFA-family task scheduling options.
    d = struct('ExecutionMode', 'serial', 'MaxWorkers', 2, 'MaxInFlight', 2, ...
        'AvailableRAMBytes', [], 'MaxEstimatedRAMFraction', .6, ...
        'PythonExecutable', "", 'GPUDevices', 0, 'MaxFitsPerGPU', 1, ...
        'CheckpointDirectory', "", 'Resume', false, 'RetryFailed', false, 'OnError', 'record');
    assert(isstruct(p) && isscalar(p) && isempty(setdiff(fieldnames(p), fieldnames(d))), ...
        'execution:GPFAOptions', 'Unknown GPFA execution option.');
    for f = string(fieldnames(d))'
        if ~isfield(p, f), p.(f) = d.(f); end
    end
    p.ExecutionMode = validatestring(p.ExecutionMode, {'serial', 'cohort'});
    p.OnError = validatestring(p.OnError, {'record', 'stop'});
    for f = ["MaxWorkers", "MaxInFlight", "MaxFitsPerGPU"]
        validateattributes(p.(f), {'numeric'}, {'scalar', 'finite', 'integer', 'positive'});
    end
    assert(p.MaxInFlight <= p.MaxWorkers, 'execution:GPFAOptions', ...
        'MaxInFlight must not exceed MaxWorkers.');
    validateattributes(p.GPUDevices, {'numeric'}, {'vector', 'real', 'finite', 'integer', 'nonnegative', 'nonempty'});
    assert(numel(unique(p.GPUDevices)) == numel(p.GPUDevices), 'execution:GPFAOptions', ...
        'GPUDevices must contain distinct zero-based CUDA ordinals.');
    p.GPUDevices = p.GPUDevices(:)';
    validateattributes(p.MaxEstimatedRAMFraction, {'numeric'}, {'scalar', 'real', 'finite', 'positive', '<=', 1});
    if ~isempty(p.AvailableRAMBytes)
        validateattributes(p.AvailableRAMBytes, {'numeric'}, {'scalar', 'real', 'finite', 'positive'});
    end
    for f = ["Resume", "RetryFailed"]
        validateattributes(p.(f), {'logical'}, {'scalar'});
    end
    assert(~p.RetryFailed || p.Resume, 'execution:GPFAOptions', 'RetryFailed requires Resume=true.');
    for f = ["PythonExecutable", "CheckpointDirectory"]
        p.(f) = string(p.(f));
        assert(isscalar(p.(f)) && ~ismissing(p.(f)), 'execution:GPFAOptions', '%s must be a scalar path.', f);
    end
    assert(~p.Resume || strlength(p.CheckpointDirectory) > 0, 'execution:GPFAOptions', ...
        'Resume requires CheckpointDirectory.');
end
