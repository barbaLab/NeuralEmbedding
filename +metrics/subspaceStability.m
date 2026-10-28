function out = subspaceStability(pre, post, options)
% SUBSPACESTABILITY Equally sized independent pre/post halves and cross halves.
% TargetTrialCounts is trials PER HALF. All four fits share sampled units and
% fixed Dimension. Distributions are reliability context, not lesion tests.
    if nargin < 3
        options = struct();
    end
    options.Mode = 'subspaceStability';
    options.Scope = 'refit';
    options.WithReplacement = false;
    out = metrics.matchedSampling({pre, post}, 'subspaceAlignment', options);
end
