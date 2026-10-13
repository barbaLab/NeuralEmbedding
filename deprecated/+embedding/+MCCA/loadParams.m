function pars = loadParams()
%LOADPARAMS Load default parameters for mCCA analysis.
%
%   DESCRIPTION
%       Return a parameter struct with default settings for Multi-set CCA.
%
%   OUTPUTS:
%       pars — parameter struct with fields:
%           mcca_k — fraction of variance retained during within-set dimension
%                    reduction (default 0.9)
%
%   USAGE:
%       pars = loadParams();

    pars = struct();
    pars.mcca_k = 0.9;
end
