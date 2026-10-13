function p = loadParams()
%LOADPARAMS Load default parameters for PCA analysis.
%
%   DESCRIPTION
%       Return the default parameter struct for PCA by calling
%       embedding.options().
%
%   OUTPUTS:
%       p — parameter struct with PCA defaults
%
%   USAGE:
%       p = loadParams();

    p = embedding.options();
end
