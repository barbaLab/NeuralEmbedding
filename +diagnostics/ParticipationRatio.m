function [PR, info] = ParticipationRatio(X, pars)
%PARTICIPATIONRATIO Numeric input: time x neurons; cells: neurons x time.
if nargin<2, pars=diagnostics.pars.ParticipationRatio(); end
[PR,info]=diagnostics.compute.participationRatio(X,pars);
end
