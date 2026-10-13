function outputs = characterize_metrics(outputDirectory)
%CHARACTERIZE_METRICS Multi-seed descriptive controls for metric validation.
%
%   Run metrics on synthetic data with controlled noise, velocity
%   shuffling, and contraction rates. Produces descriptive statistics
%   (no inferential p-values) to verify metric behavior.
%
%   INPUTS:
%       outputDirectory — directory to save results (created if missing)
%
%   OUTPUTS:
%       outputs — struct with fields:
%           noiseCharacterization, velocityControl, contraction,
%           interpretation
%
%   SYNTHETIC TESTS
%       1. Noise: 8 seeds × 3 noise levels × 3 metrics on circular
%          trajectories with additive Gaussian noise.
%       2. Velocity control: state-fixed velocity shuffle to diagnose the
%          kernel (not a new trajectory).
%       3. Contraction: exponential rates to verify event convergence.
%
%   USAGE:
%       outputs = characterize_metrics('output/');

    if ~isfolder(outputDirectory)
        mkdir(outputDirectory);
    end

    rows = {};
    controls = {};
    ti = linspace(-1, 1, 81)';

    % --- Noise characterization ---
    for seed = 1:8
        stream = RandStream('Threefry', 'Seed', seed);
        for noise = [0, 0.03, 0.15]
            Z = cell(8, 1);
            for j = 1:8
                Z{j} = [cos(2*pi*ti + j*0.06), sin(2*pi*ti + j*0.06)] + ...
                    noise * randn(stream, 81, 2);
            end
            in = make(Z, ti);
            names = ["trajectoryDispersion", "tangling", "localFlowConsistency"];

            for name = names
                q = metrics.evaluate(in, name);
                rows{end+1} = table(seed, noise, name, q.value, q.status, ...
                    'VariableNames', {'Seed', 'ObservationNoiseSD', 'Metric', ...
                        'Value', 'Status'});
            end
        end

        % --- Velocity control: state-fixed shuffle ---
        p = metrics.registry('localFlowConsistency').defaultOptions;
        Z = cell(8, 1);
        for j = 1:8
            phase = 2*pi*ti + j*0.09;
            Z{j} = [cos(phase), sin(phase)];
        end
        in = make(Z, ti);
        q = metrics.evaluate(in, 'localFlowConsistency');
        a = metrics.internal.points(in, p, true);
        indices = find(a.valid);
        shuffled = a.V;
        shuffled(indices, :) = a.V(indices(randperm(stream, numel(indices))), :);
        control = velocityScore(a, shuffled, p);
        controls{end+1} = table(seed, q.value, control, ...
            'VariableNames', {'Seed', 'AlignedFlow', 'StateFixedVelocityShuffle'});
    end

    % --- Contraction rate characterization ---
    contraction = {};
    for rate = [-1, 0, 1]
        Z = cell(7, 1);
        for j = 1:7
            Z{j} = [ti, zeros(size(ti))] + exp(-rate*ti) * [j*0.1, 0];
        end
        in = make(Z, ti);
        q = metrics.evaluate(in, 'eventConvergence', ...
            'PreWindow', [-0.8, -0.4], 'EventWindow', [0.2, 0.6]);
        expected = rate * (mean(ti(ti >= 0.2 & ti <= 0.6)) - ...
            mean(ti(ti >= -0.8 & ti <= -0.4)));
        contraction{end+1} = table(rate, q.value, expected, q.value - expected, ...
            'VariableNames', {'ContractionRate', 'Measured', 'Analytic', 'Error'});
    end

    outputs = struct(...
        'noiseCharacterization', vertcat(rows{:}), ...
        'velocityControl', vertcat(controls{:}), ...
        'contraction', vertcat(contraction{:}), ...
        'interpretation', 'Descriptive synthetic characterization.');

    writetable(outputs.noiseCharacterization, fullfile(outputDirectory, ...
        'noise_characterization.csv'));
    writetable(outputs.velocityControl, fullfile(outputDirectory, ...
        'velocity_control.csv'));
    writetable(outputs.contraction, fullfile(outputDirectory, ...
        'contraction.csv'));
    save(fullfile(outputDirectory, 'characterization.mat'), 'outputs');
end


% =========================================================================
% Local helper functions
% =========================================================================

function in = make(Z, time)
%MAKE Create metrics input from synthetic data.

    meta = struct('AnimalID', 'synthetic', 'SessionID', 'fixture', ...
        'Phase', 'Pre', 'Area', 'synthetic', ...
        'ConditionID', 'task', 'TrialID', 't' + string((1:numel(Z))'), ...
        'coordinates', struct('name', 'explicitGeometry', 'units', 'a.u.', ...
            'causal', false, 'supervision', 'unsupervised'), ...
        'preprocessing', struct());

    in = metrics.input(Z, time, meta);
end


function value = velocityScore(a, V, p)
%VELOCITYSCORE Compute velocity score for local flow consistency control.

    good = find(a.valid);
    F = nan(size(a.valid));

    for i = good'
        candidates = good(a.original(good) ~= a.original(i));
        distance = sum((a.Z(candidates, :) - a.Z(i, :)).^2, 2);
        [~, order] = sort(distance);
        candidates = candidates(order);
        [~, ix] = unique(a.original(candidates), 'stable');
        candidates = candidates(sort(ix));
        candidates = candidates(1:p.K);

        cosines = (V(candidates, :) * V(i, :)') ./ ...
            (vecnorm(V(candidates, :), 2, 2) * norm(V(i, :)));
        F(i) = metrics.internal.quantile(cosines, ones(p.K, 1), 0.5);
    end

    med = zeros(max(a.trial), 1);
    for j = 1:numel(med)
        ok = a.trial == j & a.valid;
        med(j) = metrics.internal.quantile(F(ok), a.weight(ok), 0.5);
    end

    value = metrics.internal.quantile(med, ones(size(med)), 0.5);
end
