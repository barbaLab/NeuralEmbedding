function out = areaView(joint, area)
% AREAVIEW Native-area subset on exactly the joint trial/split population.
%   Unit selections and control labels are preserved. This is useful for
%   fair same-count RFA/S1/JOINT sensitivities; no trial pairing is inferred.
    area = upper(string(area));
    if area == "PM"
        area = "RFA";
    end
    assert(ismember(area, ["RFA", "S1"]), 'datareader:Area', 'Choose RFA/PM or S1.');
    U = datareader.unitManifest(joint.unitManifest);
    keep = U.area == area;
    assert(any(keep), 'datareader:JointUnits', 'Requested area has no units.');
    out = joint;
    out.unitManifest = U(keep, :);
    out.ensembleView = area;
    out.counts = cellfun(@(x)x(keep, :), joint.counts, 'UniformOutput', false);
end
