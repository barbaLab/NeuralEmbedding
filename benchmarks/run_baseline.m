function report = run_baseline(fixture, outputDirectory, options)
% RUN_BASELINE Lock a fixture and three repeated serial reference measurements.
% Data and output directories should be outside the source tree.
    if nargin < 3
        options = struct();
    end
    options.OutputDirectory = outputDirectory;
    report = performance.benchmark(fixture, options);
end
