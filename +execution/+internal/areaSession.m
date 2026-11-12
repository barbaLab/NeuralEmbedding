function session = areaSession(session, area)
% AREASESSION Dispatch one area's counts while preserving all trial metadata.
    units = string(session.area) == string(area);
    if any(strcmpi(area, ["All", "AllNeurons"]))
        units = true(size(units));
    end
    if ~any(units)
        return
    end  % preserve the explicit absent-area error
    session.counts = cellfun(@(x)x(units, :), session.counts, 'UniformOutput', false);
    session.unitIds = session.unitIds(units);
    session.area = session.area(units);
end
