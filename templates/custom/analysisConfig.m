function cfg = analysisConfig()
% ANALYSISCONFIG Public template for analysis configuration.
%
%   Copy to custom/ before setting private values.
%   Templates directory is deliberately not added to MATLAB path.
%
%   DEFAULTS:
%       inputFile, outputDirectory — must be set
%       seed — 1
%       fitOptions — embedding.options()
%       analysisRole, trialPopulation — 'UNRESOLVED'
%
%   USAGE:
%       cfg = analysisConfig();

    cfg = struct('inputFile', '', 'outputDirectory', '', 'seed', 1, ...
        'fitOptions', embedding.options(), 'metricOptions', struct(), ...
        'analysisRole', 'UNRESOLVED', 'trialPopulation', 'UNRESOLVED');

    % Set identifiers, windows, targets and scientific choices locally.
end
