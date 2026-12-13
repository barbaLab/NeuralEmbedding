function view = populationView(session, population)
% POPULATIONVIEW Select the QC units of one population from an aligned session tensor.
%   VIEW = datareader.populationView(SESSION, POPULATION) keeps the QC-valid
%   units of POPULATION, which is one of:
%     - an area label of the unit manifest, for example "S1";
%     - "all", every area of the unit manifest pooled;
%     - struct('name', NAME, 'areas', AREAS), a named union of areas.
%   source_row refers to rows in SESSION.counts, globally across areas. A
%   population of two or more areas requires QC units in each of them and
%   verified synchrony on every trial. VIEW.unitCounts has one row per area
%   (variables area, n).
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
    [name, areas] = resolvePopulation(population, U);
    keep = U.qc_valid & ismember(U.area, areas);
    if numel(areas) > 1
        assert(all(ismember(areas, U.area(keep))) && all(T.sync_verified == "true"), ...
            'datareader:Pooling', 'Pooled fits require QC units in every area and verified synchrony.');
    end
    assert(any(keep), 'datareader:Population', 'No QC units for this population.');
    U = sortrows(U(keep, :), 'source_row');
    counts = cellfun(@(x)x(U.source_row, :), D(T.source_index), 'UniformOutput', false);
    time = session.time(:);
    assert(all(cellfun(@(x)size(x, 2) == numel(time), counts)), ...
        'datareader:PopulationTime', 'Trial tensors must share the declared time grid.');
    [area, ~, ix] = unique(U.area);
    unitCounts = table(area, accumarray(ix, 1), 'VariableNames', {'area', 'n'});
    view = struct('population', name, 'counts', {counts}, 'time', time, ...
        'manifest', T, 'unitManifest', U, 'unitCounts', unitCounts);
end

function [name, areas] = resolvePopulation(population, U)
% resolvePopulation Name and area labels of a population specification.
    if isstruct(population)
        assert(isscalar(population) && all(isfield(population, {'name', 'areas'})), ...
            'datareader:Population', 'A population struct needs the fields name and areas.');
        name = string(population.name);
        areas = upper(strtrim(string(population.areas(:))));
    elseif lower(string(population)) == "all"
        name = "all";
        areas = unique(U.area(U.area ~= "UNKNOWN"));
    else
        name = upper(strtrim(string(population)));
        areas = name;
    end
    assert(isscalar(name) && strlength(name) > 0 && ~isempty(areas), ...
        'datareader:Population', 'A population needs a name and at least one area.');
end
