function plans = epochSensitivityConfigs(cfg, seeds)
% EPOCHSENSITIVITYCONFIGS Prespecified windows and separate count controls.
%   Each plan needs its own new output directory. Window choices are not
%   ranked by lesion differences or behavioural association.
    if nargin < 1
        cfg = struct();
    end
    if nargin < 2
        seeds = 1:8;
    end
    cfg = execution.options(cfg, "epoch");
    plans = struct('name', {}, 'config', {});
    for duration = [.3 .5 .8 Inf]
        p = cfg;
        p.fitEpochs = cfg.fitEpochs(1);
        p.fitEpochs.name = 'fullTrial';
        if isfinite(duration)
            p.fitEpochs.name = 'movement';
            p.fitEpochs.referenceEvent = 'grasp';
            p.fitEpochs.windowSec = [-duration/2 duration/2];
        end
        plans(end+1) = struct('name', "window_"+string(duration), 'config', p); %#ok<AGROW>
    end
    for seed = seeds(:)'
        p = cfg;
        p.unitCountMode = 'equalCount';
        p.unitCountSeed = seed;
        plans(end+1) = struct('name', "equalCount_seed_"+seed, 'config', p); %#ok<AGROW>
    end
end
