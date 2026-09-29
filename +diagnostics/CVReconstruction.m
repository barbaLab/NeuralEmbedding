function out = CVReconstruction(D, pars)
%CVRECONSTRUCTION Whole-trial nested PCA prediction, replacing row-wise CV.
% Raw binned count TRIAL CELLS required; this predicts withheld neurons.
if nargin<2, pars=diagnostics.pars.CVReconstruction(); end
assert(iscell(D),'diagnostics:Trials','Pass one neuron x time count matrix per trial.');
dims=pars.dims; pars=rmfield(pars,'dims');
out=embedding.crossValidate(D,"PCA",dims,pars);
end
