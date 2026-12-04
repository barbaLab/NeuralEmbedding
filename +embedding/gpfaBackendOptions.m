function p = gpfaBackendOptions(p)
% GPFABACKENDOPTIONS Optional GPFA solver settings, nested in embedding.options.
%   device: auto/cpu/cuda/cuda:N; precision: float64 (default) or float32.
%   mgplvm uses learningRate=.05, mcSamples=5, burnin=100, ard=true.
%   ardThreshold=.01 only defines a relevance diagnostic; output rank is fixed.
%   frequency uses taper='none' (generic upstream demo) or 'hamming'.
%   useCutTrials=false preserves full BlockInverse training sequences.
%   Fit acceptance uses fitWindow=3 stable checks; BlockInverse/frequency
%   reject relative objective decreases > objectiveDecreaseTolerance=1e-6.
%   bGPFA: fitCheckEvery=25, fitMcSamples=32 per independent fixed MC bank,
%   fitParameterTolerance=1e-3. Checks use full-weight ELBO after burnin.
%   Test-time bGPFA inference (separate from training): inferMaxSteps=500,
%   inferLearningRate=.05, inferBurnin=20, inferMcSamples=5, inferTolerance=1e-4
%   (relative loss change over 25 steps; 0 disables), scoreMcSamples=32.
%   minTimescaleMs=0 (frequency GPFA only): lower bound on every GP
%   timescale, applied as a projection after each timescale update. 0 keeps
%   the unconstrained upstream behaviour. Used by embedding.fitWithQuality;
%   a floored fit is a constrained model and its acceptance still requires
%   a non-decreasing objective.
    if nargin == 0
        p = struct();
    end
    d = struct('device', 'auto', 'precision', 'float64', 'learningRate', .05, ...
        'mcSamples', 5, 'burnin', 100, 'ard', true, 'ardThreshold', .01, ...
        'useCutTrials', false, 'taper', 'none', 'inferMaxSteps', 500, ...
        'inferLearningRate', .05, 'inferBurnin', 20, 'inferMcSamples', 5, ...
        'inferTolerance', 1e-4, 'scoreMcSamples', 32, ...
        'fitWindow', 3, 'objectiveDecreaseTolerance', 1e-6, ...
        'fitCheckEvery', 25, 'fitMcSamples', 32, 'fitParameterTolerance', 1e-3, ...
        'minTimescaleMs', 0);
    assert(isstruct(p) && isscalar(p), 'embedding:BackendOptions', ...
        'gpfaBackend must be a scalar struct.');
    assert(isempty(setdiff(fieldnames(p), fieldnames(d))), ...
        'embedding:BackendOptions', 'Unknown gpfaBackend option.');
    for f = string(fieldnames(d))'
        if ~isfield(p, f)
            p.(f) = d.(f);
        end
    end
    p.device = char(string(p.device));
    assert(isscalar(string(p.device)) && ...
        ~isempty(regexp(p.device, '^(auto|cpu|cuda(:[0-9]+)?)$', 'once')), ...
        'embedding:BackendOptions', 'Use device auto, cpu, cuda or cuda:N.');
    p.precision = validatestring(p.precision, {'float64', 'float32'});
    p.taper = validatestring(p.taper, {'none', 'hamming'});
    validateattributes(p.learningRate, {'numeric'}, {'scalar', 'real', 'finite', 'positive'});
    validateattributes(p.mcSamples, {'numeric'}, {'scalar', 'integer', 'positive'});
    validateattributes(p.burnin, {'numeric'}, {'scalar', 'integer', 'positive'});
    validateattributes(p.ardThreshold, {'numeric'}, {'scalar', '>', 0, '<=', 1});
    for f = ["inferMaxSteps", "inferBurnin", "inferMcSamples", "scoreMcSamples"]
        validateattributes(p.(f), {'numeric'}, {'scalar', 'integer', 'positive'});
    end
    validateattributes(p.inferLearningRate, {'numeric'}, {'scalar', 'real', 'finite', 'positive'});
    validateattributes(p.inferTolerance, {'numeric'}, {'scalar', 'real', 'finite', 'nonnegative'});
    for f = ["fitWindow", "fitCheckEvery", "fitMcSamples"]
        validateattributes(p.(f), {'numeric'}, {'scalar', 'real', 'finite', 'integer', 'positive'});
    end
    validateattributes(p.objectiveDecreaseTolerance, {'numeric'}, {'scalar', 'real', 'finite', 'nonnegative'});
    validateattributes(p.fitParameterTolerance, {'numeric'}, {'scalar', 'real', 'finite', 'positive'});
    validateattributes(p.minTimescaleMs, {'numeric'}, {'scalar', 'real', 'finite', 'nonnegative'});
    for f = ["ard", "useCutTrials"]
        validateattributes(p.(f), {'logical'}, {'scalar'});
    end
end

