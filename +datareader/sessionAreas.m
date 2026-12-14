function payloads = sessionAreas(s)
% SESSIONAREAS Extract native area payloads with explicit stored tensor keys.
%   PAYLOADS = datareader.sessionAreas(S) returns one payload per area of
%   S.unitManifest (UNKNOWN excluded), in sorted area order, as a cell
%   column for datareader.ensembleViews. Each payload's trial keys come from
%   the trial-manifest column datareader.areaKeyColumn(area).
%   Requires audited session manifests. This function does not verify them
%   by inference from array order; all verification flags remain unchanged.
    T = datareader.trialManifest(s.trialManifest);
    U = datareader.unitManifest(s.unitManifest);
    D = datareader.trials(s.counts);
    n = numel(D);
    rows = find(isfinite(T.source_index));
    assert(numel(rows) == n && isequal(sort(T.source_index(rows)), (1:n)'), ...
        'datareader:SourceIndex', 'Manifest must map every supplied tensor index exactly once.');
    [~, order] = sort(T.source_index(rows));
    rows = rows(order);
    assert(numel(unique(T.animal_id+"/"+T.session_id)) == 1 && ...
        all(T.animal_id == string(s.animal) & T.session_id == string(s.session)), ...
        'datareader:Session', 'Manifest identity disagrees with normalized session.');
    time = double(s.time(:)');
    dt = median(diff(time));
    assert(all(abs(diff(time)-dt) < 1e-9), 'datareader:Bins', 'A regular observation grid is required.');
    edges = [time-dt/2, time(end)+dt/2];
    name = "GraspStarted";
    if isfield(s, 'alignmentEvent')
        name = string(s.alignmentEvent);
    end
    areas = unique(U.area(U.area ~= "UNKNOWN"));
    assert(~isempty(areas), 'datareader:AreaPayload', 'No native units in the session.');
    payloads = cell(numel(areas), 1);
    for a = 1:numel(areas)
        ix = find(U.area == areas(a));
        source = U.source_row(ix);
        assert(max(source) <= size(D{1}, 1), 'datareader:UnitManifest', 'Unit source rows exceed tensor rows.');
        column = datareader.areaKeyColumn(areas(a));
        assert(ismember(column, string(T.Properties.VariableNames)), 'datareader:AreaPayload', ...
            'The trial manifest has no %s column for area %s.', column, areas(a));
        % Source keys are tensor keys, not manifest row positions.
        payloads{a} = struct('counts', {cellfun(@(x)x(source, :), D, 'UniformOutput', false)}, ...
            'trialKeys', T.(column)(rows), 'time', time, 'binEdges', edges, 'alignmentEvent', name, ...
            'graspTimes', T.grasp_time(rows), 'unitManifest', U(ix, :));
    end
end
