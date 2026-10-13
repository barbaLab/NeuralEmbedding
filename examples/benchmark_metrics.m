function report = benchmark_metrics(outputFile)
%BENCHMARK_METRICS Benchmark metric performance across chunk sizes.
%
%   Measures computation time and peak memory on synthetic data with
%   different chunk sizes. Results must be exact (block-size independent).
%
%   INPUTS:
%       outputFile — path to save results (.mat file)
%
%   OUTPUTS:
%       report — struct with fields:
%           results, matlabVersion, platform, peakMemoryMethod,
%           allocationBound, approximation, sourceRevision
%
%   USAGE:
%       report = benchmark_metrics('output.mat');

    time = linspace(0, 2, 128)';  % 128 time points over [0, 2]
    Z = cell(12, 1);

    for j = 1:12
        Z{j} = [cos(3*time + j*0.07), sin(3*time + j*0.07), time, 0.1*j*time.^2];
    end

    meta = struct('AnimalID', 'synthetic', 'SessionID', 'benchmark', ...
        'Phase', 'Pre', 'Area', 'synthetic', ...
        'ConditionID', 'task', 'TrialID', 't' + string((1:12)'), ...
        'coordinates', struct('name', 'explicitGeometry', 'units', 'a.u.', ...
            'causal', false, 'supervision', 'unsupervised'), ...
        'preprocessing', struct());

    in = metrics.input(Z, time, meta);
    rows = {};

    metrics.evaluate(in, 'tangling', 'ChunkSize', 16);  % warm code loading

    for name = ["tangling", "localFlowConsistency"]
        first = [];
        for chunk = [16, 128, 256]
            before = peakBytes();
            started = tic;
            q = metrics.evaluate(in, name, 'ChunkSize', chunk);
            seconds = toc(started);
            after = peakBytes();

            if isempty(first)
                first = q.value;
            end

            assert(q.valid && abs(q.value - first) < 1e-10, ...
                'metrics:Benchmark', 'Exact block-size parity failed.');

            rows{end+1} = table(name, chunk, 12, 128, 4, seconds, ...
                before, after, q.value, ...
                'VariableNames', {'Metric', 'ChunkSize', 'NTrials', ...
                    'PointsPerTrial', 'Dimensions', 'Seconds', ...
                    'ProcessPeakBytesBefore', 'ProcessPeakBytesAfter', 'Value'});
        end
    end

    report = struct('results', vertcat(rows{:}), ...
        'matlabVersion', version, 'platform', computer, ...
        'peakMemoryMethod', 'Windows System.Diagnostics.Process.PeakWorkingSet64', ...
        'allocationBound', 'Each pair matrix is at most ChunkSize x validPoints', ...
        'approximation', 'none', ...
        'sourceRevision', metrics.sourceRevision());

    save(outputFile, 'report');
    writetable(report.results, strrep(outputFile, '.mat', '.csv'));
    disp(report.results);
end


function bytes = peakBytes()
%PEAKBYTES Get peak working set memory (Windows only).

    bytes = NaN;
    if ispc
        process = System.Diagnostics.Process.GetCurrentProcess();
        process.Refresh();
        bytes = double(process.PeakWorkingSet64);
    end
end
