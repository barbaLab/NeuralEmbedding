function out = areaView(joint, area)
% AREAVIEW Native-area subset on exactly the joint trial/split population.
%   OUT = datareader.areaView(JOINT, AREA) keeps the units of AREA (any
%   area label of the view). Unit selections and control labels are
%   preserved. This is useful for fair same-count per-area/JOINT
%   sensitivities; no trial pairing is inferred.
    area = upper(strtrim(string(area)));
    U = datareader.unitManifest(joint.unitManifest);
    assert(ismember(area, U.area), 'datareader:Area', 'The view has no area %s.', area);
    keep = U.area == area;
    assert(any(keep), 'datareader:JointUnits', 'Requested area has no units.');
    out = joint;
    out.unitManifest = U(keep, :);
    out.ensembleView = area;
    out.counts = cellfun(@(x)x(keep, :), joint.counts, 'UniformOutput', false);
end
