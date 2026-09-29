function out = ParallelAnalysis(X, p)
%PARALLELANALYSIS Trial-aware surrogate spectra, not a universal intrinsic rank.
% Numeric input: samples x neurons; cells: neurons x time.
% circularShift assumes within-trial stationarity; trialShuffle preserves PSTHs
% and tests correspondence within condition/length, not all task structure.
if nargin<2, p=diagnostics.pars.ParallelAnalysis(); end
out=diagnostics.compute.parallelAnalysis(X,p);
end
