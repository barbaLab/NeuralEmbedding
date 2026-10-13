function p = loadParams()
%LOADPARAMS Load default parameters for GPFA analysis.
%
%   DESCRIPTION
%       Return the default parameter struct for GPFA by calling
%       embedding.options().
%
%   OUTPUTS:
%       p — parameter struct with GPFA defaults
%
%   USAGE:
%       p = loadParams();

    p = embedding.options();
end
