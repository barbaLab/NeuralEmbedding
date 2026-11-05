function cfg = epochOptions(cfg)
% EPOCHOPTIONS Independent fitting, inference and evaluation contexts.
%   Defaults are exploratory candidates, not locked R03 endpoints.
    if nargin < 1
        cfg = struct();
    end
    full = struct('name', 'fullTrial', 'referenceEvent', '', 'windowSec', []);
    movement = struct('name', 'movement', 'referenceEvent', 'grasp', 'windowSec', [-.25 .25]);
    pre = struct('name', 'preReach', 'referenceEvent', 'reachOnset', 'windowSec', [-.5 0]);
    d = struct('populations', ["PM", "S1", "ALLneurons"], 'methods', "PCA", ...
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
