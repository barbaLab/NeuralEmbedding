function name = areaKeyColumn(area)
% AREAKEYCOLUMN Trial-manifest column holding one area's tensor trial keys.
%   NAME = datareader.areaKeyColumn(AREA) returns "<area>_source_trial_key"
%   with the area label lower-cased and made a valid table variable name,
%   for example "s1_source_trial_key". AREA may be a string array.
%
%   See also datareader.trialManifest, datareader.sessionAreas.
    name = string(matlab.lang.makeValidName(lower(strtrim(string(area)))+"_source_trial_key"));
end
