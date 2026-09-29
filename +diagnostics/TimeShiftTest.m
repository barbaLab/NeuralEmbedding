function out = TimeShiftTest(X, labels, pars)
%TIMESHIFTTEST Circular time-shift shuffle for peri-event sequential data.
%   Preserves within-neuron autocorrelation (important for spike-rate
%   data aligned to grasping events) while breaking event-locked structure.
%   Use as an alternative or complement to iid label shuffles.
%
%   Usage:
%       pars = diagnostics.pars.TimeShiftTest();
%       out  = diagnostics.TimeShiftTest(X, labels, pars);
%
%   Input:
%       X      - [T x N] neural matrix (time bins x channels).
%       labels - [T x 1] condition labels.
%       pars   - struct from diagnostics.pars.TimeShiftTest().
%
%   Output:
%       out.obs_accuracy  - observed cross-validated accuracy.
%       out.null_accuracy - [nPerm x 1] null distribution.
%       out.pvalue        - one-tailed permutation p-value.
%       out.effect_z      - standardised effect size.

if nargin < 3
    pars = diagnostics.pars.TimeShiftTest();
end

out = diagnostics.compute.timeShiftTest(double(X), labels(:), pars);
end
