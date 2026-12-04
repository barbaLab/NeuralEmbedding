function report = run_kernel_benchmarks(outputDirectory)
% RUN_KERNEL_BENCHMARKS Repeated numerical parity/timing on declared test sizes.
%   report = run_kernel_benchmarks(newDirectory) measures reference/optimized
%   classical GPFA leave-one-unit-out predictions, exact local-flow selection
%   and distance prototypes.
%   Each configuration has a warmup and three timing repetitions. Models,
%   fixture hashes, parameters and environment are retained for reproduction.
%   Synthetic timing results do not imply an R03 cohort speedup.
%
%   See also performance.compareResults, run_scaling, embedding.predictUnits.
    assert(~isfolder(outputDirectory), 'performance:LockedOutput', 'Choose a new output directory.');
    mkdir(outputDirectory);
    stream = RandStream('Threefry', 'Seed', 1603);
    rows = {};
    fixtures = cell(3, 1);
    sizes = [8 24;32 64;128 128];
    for j = 1:size(sizes, 1)
        N = sizes(j, 1);
        T = sizes(j, 2);
        D = cell(6, 1);
        for k = 1:6
            D{k} = randi(stream, 5, N, T);
        end
        model = embedding.fit(D, 'FA', struct('dimension', 2, 'standardize', true, 'tolerance', 1e-3));
        fixtures{j} = struct('counts', {D}, 'model', model, 'hash', performance.hash(D));
        for method = "GPFA"
            m = model;
            m.method = char(method);
            m.params.covType = 'rbf';
            m.params.gamma = [.02 .07];
            m.params.eps = [.001 .001];
            m.params.notes = struct('RforceDiagonal', true);
            optimized = struct('Backend', 'optimized', 'LogDensity', false);
            reference = struct('LogDensity', false);
            a = embedding.predictUnits(m, D, "each", reference);
            b = embedding.predictUnits(m, D, "each", optimized);
            parity = performance.compareResults(b.trials, a.trials, struct('AbsTol', 1e-7, 'RelTol', 1e-6));
            assert(parity.passed, 'performance:Parity', 'Prediction parity failed.');
            for rep = 1:3
                began = tic;
                embedding.predictUnits(m, D, "each", reference);
                old = toc(began);
                began = tic;
                embedding.predictUnits(m, D, "each", optimized);
                candidate = toc(began);
                rows{end+1} = table("prediction_"+method, N, T, rep, old, candidate, old/candidate, ...
                    'VariableNames', {'Kernel', 'N', 'T', 'Repetition', 'ReferenceSeconds', 'CandidateSeconds', 'Speedup'});  %#ok<AGROW>
            end
        end
    end
    for points = [1536 5004]
        nt = 12;
        T = points/nt;
        time = linspace(0, 2, T)';
        Z = cell(nt, 1);
        for j = 1:nt
            Z{j} = [cos(3*time+j*.07), sin(3*time+j*.07), time, .1*j*time.^2];
        end
        meta = struct('AnimalID', "synthetic", 'SessionID', "kernel", 'Phase', "Pre", 'Area', "A", ...
            'ConditionID', "task", 'TrialID', "t"+string((1:nt)'), ...
            'coordinates', struct('name', 'geometry', 'units', 'a.u.', 'causal', false, 'supervision', 'unsupervised'), ...
            'preprocessing', struct());
        in = metrics.input(Z, time, meta);
        a = metrics.evaluate(in, 'localFlowConsistency');
        b = metrics.evaluate(in, 'localFlowConsistency', 'NeighborBackend', 'topK');
        assert(isequal(a.byTime.NeighborIDs, b.byTime.NeighborIDs) && isequal(a.byTime.NeighborDistances, b.byTime.NeighborDistances), ...
            'performance:Parity', 'Exact neighbor identity/distance gate failed.');
        for rep = 1:3
            began = tic;
            metrics.evaluate(in, 'localFlowConsistency');
            old = toc(began);
            began = tic;
            metrics.evaluate(in, 'localFlowConsistency', 'NeighborBackend', 'topK');
            candidate = toc(began);
            rows{end+1} = table("exact_neighbors", points, 4, rep, old, candidate, old/candidate, ...
                'VariableNames', {'Kernel', 'N', 'T', 'Repetition', 'ReferenceSeconds', 'CandidateSeconds', 'Speedup'});  %#ok<AGROW>
        end
    end
    report = struct('results', vertcat(rows{:}), 'environment', performance.environment(), 'fixtures', {fixtures}, ...
        'memoryPeak', 'not measured', 'warmups', 1, 'repetitions', 3);
    save(fullfile(outputDirectory, 'results.mat'), 'report', '-v7.3');
    writetable(report.results, fullfile(outputDirectory, 'kernels.csv'));
end
