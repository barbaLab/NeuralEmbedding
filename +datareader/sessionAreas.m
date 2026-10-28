function [rfa, s1] = sessionAreas(s)
% SESSIONAREAS Extract native area payloads with explicit stored tensor keys.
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
    payload = cell(2, 1);
    for a = 1:2
        area = ["RFA", "S1"];
        ix = find(U.area == area(a));
        assert(~isempty(ix), 'datareader:AreaPayload', 'No native units for %s.', area(a));
        source = U.source_row(ix);
        assert(max(source) <= size(D{1}, 1), 'datareader:UnitManifest', 'Unit source rows exceed tensor rows.');
        % Source keys are tensor keys, not manifest row positions.
        key = T.rfa_source_trial_key(rows);
        if a == 2
            key = T.s1_source_trial_key(rows);
        end
        payload{a} = struct('counts', {cellfun(@(x)x(source, :), D, 'UniformOutput', false)}, ...
            'trialKeys', key, 'time', time, 'binEdges', edges, 'alignmentEvent', name, ...
            'graspTimes', T.grasp_time(rows), 'unitManifest', U(ix, :));
    end
    rfa = payload{1};
    s1 = payload{2};
end
