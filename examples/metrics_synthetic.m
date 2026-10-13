function results = metrics_synthetic(outputDirectory)
%METRICS_SYNTHETIC Run all metrics on reproducible synthetic data.
%
%   Generate synthetic spike counts from a Poisson-like model, fit a
%   Factor Analysis model, and run the full metric suite on the embedding.
%
%   INPUTS:
%       outputDirectory — (optional) directory to save results
%                         Defaults to temp directory with timestamp.
%
%   OUTPUTS:
%       results — cell array of metric evaluation results
%
%   DATA GENERATION
%       12 trials × 24 bins × 6 units. Firing probability:
%       0.15 + (1:6)' × 0.035 × (1 + sin((0:23)×0.25 + j×0.03))
%
%   METRICS EVALUATED
%       cvPrediction, sharedVariance, trajectoryDispersion, tangling,
%       effectiveDimensionality, subspaceAlignment, flowPredictability,
%       taskPhaseDecoding, eventConvergence, localFlowConsistency
%
%   USAGE:
%       results = metrics_synthetic();

    if nargin < 1
        outputDirectory = fullfile(tempdir, ...
            ['metric_example_', char(datetime('now', 'Format', 'yyyyMMdd_HHmmss'))]);
    end

    s = RandStream('Threefry', 'Seed', 104);
    time = (-12:11)' * 0.02;
    counts = cell(12, 1);

    for j = 1:12
        probability = 0.15 + (1:6)' * 0.035 * (1 + sin((0:23) * 0.25 + j * 0.03));
        counts{j} = zeros(6, 24);
        for repeat = 1:12
            counts{j} = counts{j} + (rand(s, 6, 24) < probability);
        end
    end

    meta = struct('AnimalID', 'syntheticAnimal', 'SessionID', 'syntheticSession', ...
        'Phase', 'Pre', 'Area', 'synthetic', ...
        'ConditionID', 'task', 'TrialID', 'trial' + string((1:12)'), ...
        'unitMatchingValidated', true, ...
        'TrialPopulation', 'synthetic; no R03 observations');

    [model, z] = embedding.fit(counts, 'FA', struct('dimension', 2, 'tolerance', 1e-3));

    in = metrics.fromEmbedding(model, z, counts, time, meta);

    for j = 1:12
        in.trials(j).TaskEpoch = repelem(["early"; "late"], 12);
    end

    results = {
        metrics.evaluate(in, 'cvPrediction', 'Method', 'FA', ...
            'DimensionGrid', [1, 2], 'InnerFolds', 2, ...
            'FitOptions', struct('tolerance', 1e-3)),
        metrics.evaluate(in, 'sharedVariance'),
        metrics.evaluate(in, 'trajectoryDispersion'),
        metrics.evaluate(in, 'tangling'),
        metrics.evaluate(in, 'effectiveDimensionality'),
        metrics.evaluate(in, 'subspaceAlignment', 'Comparison', in),
        metrics.evaluate(in, 'flowPredictability', ...
            'HorizonsSeconds', [0.02, 0.04], 'InnerFolds', 2),
        metrics.evaluate(in, 'taskPhaseDecoding', ...
            'ClassNames', ["early", "late"], 'InnerFolds', 2),
        metrics.evaluate(in, 'eventConvergence', ...
            'PreWindow', [-0.2, -0.1], 'EventWindow', [0, 0.1]),
        metrics.evaluate(in, 'localFlowConsistency')
    };

    metrics.export(results, outputDirectory);
end
