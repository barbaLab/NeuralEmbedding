function view = populationView(session, population)
% POPULATIONVIEW Select QC units from an already aligned session tensor.
%   source_row refers to rows in SESSION.counts, globally across areas.
%   ALLneurons requires both areas and verified simultaneous observations.
%   PM follows the established RFA alias; original anatomical labels persist.
    T = datareader.trialManifest(session.trialManifest);
    U = datareader.unitManifest(session.unitManifest);
    D = datareader.trials(session.counts);
    assert(all(T.animal_id == string(session.animal) & T.session_id == string(session.session)), ...
        'datareader:Session', 'Trial identities disagree with session.');
    assert(all(U.animal_id == string(session.animal) & U.session_id == string(session.session)), ...
        'datareader:Session', 'Unit identities disagree with session.');
    assert(numel(unique(U.source_row)) == height(U) && max(U.source_row) <= size(D{1}, 1), ...
        'datareader:PopulationRows', 'Require unique global source rows in the joint session tensor.');
    T = sortrows(T(T.selected_for_neural, :), 'sample_id');
    assert(all(T.source_index <= numel(D)), 'datareader:SourceIndex', 'Missing source tensor.');
    population = string(validatestring(population, {'PM', 'S1', 'ALLneurons'}));
    keep = U.qc_valid;
    if population == "PM"
        keep = keep & U.area == "RFA";
    elseif population == "S1"
        keep = keep & U.area == "S1";
    else
        keep = keep & ismember(U.area, ["RFA", "S1"]);
        assert(all(ismember(["RFA", "S1"], U.area(keep))) && all(T.sync_verified == "true"), ...
            'datareader:Pooling', 'Pooled fits require both areas and verified synchrony.');
    end
    assert(any(keep), 'datareader:Population', 'No QC units for this population.');
    U = sortrows(U(keep, :), 'source_row');
    counts = cellfun(@(x)x(U.source_row, :), D(T.source_index), 'UniformOutput', false);
    time = session.time(:);
    assert(all(cellfun(@(x)size(x, 2) == numel(time), counts)), ...
        'datareader:PopulationTime', 'Trial tensors must share the declared time grid.');
    view = struct('population', population, 'counts', {counts}, 'time', time, ...
        'manifest', T, 'unitManifest', U, 'nPM', sum(U.area == "RFA"), ...
        'nS1', sum(U.area == "S1"));
end
