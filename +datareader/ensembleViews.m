function [views, audit, maximal] = ensembleViews(payloads, manifest, options)
% ENSEMBLEVIEWS Align simultaneous populations by manifest source keys.
%   [views,audit,maximal] = datareader.ensembleViews(payloads,T,options)
%   PAYLOADS is a cell array with one payload per area, as returned by
%   datareader.sessionAreas. Each payload contains counts (units x bins
%   trial cells), trialKeys, time, binEdges, alignmentEvent, graspTimes and
%   unitManifest, whose units all belong to one area. Row order is
%   irrelevant: the trial-manifest column datareader.areaKeyColumn(area)
%   links each physical sample to that area's key.
%   VIEWS holds one view per area (sorted area order) on the sorted common
%   eligible keys, then, for two or more areas with sufficient provenance,
%   the pooled view with ensembleView "JOINT". MAXIMAL are separate
%   area-only coverage populations and must not be directly subtracted
%   from JOINT. AUDIT has one row per selected sample: matched_areas,
%   common, and reason (UNMATCHED_<AREA>_TRIAL, JOINT_PROVENANCE_<STATUS>).
%
%   Unknown identity/synchrony can run only with AllowProvisional=true.
%   Explicitly false synchrony, mismatched grids/events or duplicate keys
%   are never repaired by zero filling or by array-row pairing.
    if nargin < 3
        options = struct();
    end
    allow = false;
    if isfield(options, 'AllowProvisional')
        allow = options.AllowProvisional;
    end
    T = datareader.trialManifest(manifest);
    assert(numel(unique(T.animal_id+"/"+T.session_id)) == 1, 'datareader:Session', 'Align one session at a time.');
    assert(iscell(payloads) && ~isempty(payloads), 'datareader:AreaPayload', ...
        'Supply a cell array with one payload per area.');
    payloads = cellfun(@checkArea, payloads(:), 'UniformOutput', false);
    areas = cellfun(@(A)A.area, payloads);
    assert(numel(unique(areas)) == numel(areas), 'datareader:AreaPayload', 'Each area needs exactly one payload.');
    [areas, order] = sort(areas(:)');
    payloads = payloads(order);
    nAreas = numel(areas);
    S = sortrows(T(T.selected_for_neural, :), 'sample_id');
    % Pair trials by recorded source keys, never by their saved row positions.
    has = false(height(S), nAreas);
    ix = zeros(height(S), nAreas);
    for a = 1:nAreas
        column = datareader.areaKeyColumn(areas(a));
        assert(ismember(column, string(S.Properties.VariableNames)), 'datareader:AreaPayload', ...
            'The trial manifest has no %s column for area %s.', column, areas(a));
        [has(:, a), ix(:, a)] = ismember(S.(column), payloads{a}.trialKeys);
        has(:, a) = has(:, a) & strlength(S.(column)) > 0;
    end
    audit = S(:, {'animal_id', 'session_id', 'sample_id', 'original_trial_id', 'trial_outcome'});
    audit.matched_areas = joinRows(has, areas);
    audit.common = all(has, 2);
    audit.reason = joinRows(~has, "UNMATCHED_"+upper(areas)+"_TRIAL");
    % Preserve area-only coverage separately from the common comparison population.
    maximal = cell(nAreas, 1);
    for a = 1:nAreas
        maximal{a} = makeView(payloads{a}, ix(has(:, a), a), S(has(:, a), :), areas(a), "MAXIMAL_COVERAGE");
    end
    common = audit.common;
    C = S(common, :);
    ix = ix(common, :);
    views = {};
    if isempty(C)
        return;
    end
    first = payloads{1};
    for a = 2:nAreas
        A = payloads{a};
        assert(isequal(first.time, A.time) && isequal(first.binEdges, A.binEdges) && ...
            first.alignmentEvent == A.alignmentEvent, 'datareader:Synchronization', 'Area grids/alignment events differ.');
    end
    if any(C.sync_verified == "false")
        error('datareader:Synchronization', 'Simultaneity is explicitly false.');
    end
    g = first.graspTimes(ix(:, 1));
    for a = 2:nAreas
        ga = payloads{a}.graspTimes(ix(:, a));
        assert(~any(isfinite(g) ~= isfinite(ga)) && all(abs(g(isfinite(g))-ga(isfinite(ga))) < 1e-9), ...
            'datareader:Synchronization', 'Area grasp timestamps differ.');
    end
    verified = C.sync_verified == "true";
    assert(all(isfinite(g(verified))) && all(abs(g(verified)-C.grasp_time(verified)) < 1e-9), ...
        'datareader:Synchronization', 'Verified synchrony requires matching manifest/area grasp times.');
    for j = find(verified)'
        assert(numel(C.bin_edges{j}) == numel(first.binEdges) && ...
            all(abs(double(C.bin_edges{j}(:))-first.binEdges(:)) < 1e-9) && ...
            C.alignment_event(j) == first.alignmentEvent, ...
            'datareader:Synchronization', 'Verified manifest bin/event metadata disagree.');
    end
    views = cell(nAreas, 1);
    for a = 1:nAreas
        views{a} = makeView(payloads{a}, ix(:, a), C, areas(a), "COMMON_TRIALS");
        assert(all(views{a}.unitManifest.animal_id == C.animal_id(1) & ...
            views{a}.unitManifest.session_id == C.session_id(1)), ...
            'datareader:Session', 'Unit and trial session identities disagree.');
    end
    if nAreas < 2
        return;
    end
    units = cellfun(@(V)V.unitManifest, views, 'UniformOutput', false);
    units = vertcat(units{:});
    gate = datareader.auditProvenance(C, units);
    status = gate.provenance_status(gate.analysis == "joint");
    if status == "blocked" || (status ~= "validated" && ~allow)
        audit.reason(common) = joinRows([strlength(audit.reason(common)) > 0, true(sum(common), 1)], ...
            [audit.reason(common), repmat("JOINT_PROVENANCE_"+upper(status), sum(common), 1)]);
        return;
    end
    assert(all(cellfun(@(V)any(V.unitManifest.qc_valid), views)), ...
        'datareader:JointUnits', 'Every area requires at least one QC-eligible unit.');
    J = views{1};
    J.ensembleView = "JOINT";
    J.unitManifest = units;
    for a = 2:nAreas
        J.counts = cellfun(@(x, y)[x;y], J.counts, views{a}.counts, 'UniformOutput', false);
    end
    J.provenanceStatus = status;
    views{end+1, 1} = J;
end
function out = joinRows(mask, labels)
% joinRows For each row, the labels where MASK is true, joined with ";".
%   LABELS is a row of labels shared by every row, or a matrix of labels per row.
    if isrow(labels)
        labels = repmat(labels, size(mask, 1), 1);
    end
    out = strings(size(mask, 1), 1);
    for r = find(any(mask, 2))'
        out(r) = join(labels(r, mask(r, :)), ";");
    end
end
function A = checkArea(A)
    required = {'counts', 'trialKeys', 'time', 'binEdges', 'alignmentEvent', 'graspTimes', 'unitManifest'};
    assert(isstruct(A) && all(isfield(A, required)), 'datareader:AreaPayload', 'Incomplete area payload.');
    A.counts = datareader.trials(A.counts);
    A.trialKeys = string(A.trialKeys(:));
    A.time = double(A.time(:)');
    A.binEdges = double(A.binEdges(:)');
    A.alignmentEvent = string(A.alignmentEvent);
    A.graspTimes = double(A.graspTimes(:));
    A.unitManifest = datareader.unitManifest(A.unitManifest);
    area = unique(A.unitManifest.area);
    assert(isscalar(area) && area ~= "UNKNOWN", 'datareader:AreaPayload', ...
        'Each payload holds the units of exactly one named area.');
    A.area = area;
    assert(numel(A.trialKeys) == numel(A.counts) && numel(unique(A.trialKeys)) == numel(A.trialKeys) && ...
        all(~ismissing(A.trialKeys) & strlength(A.trialKeys) > 0), 'datareader:DuplicateTrial', 'Invalid/duplicate area trial keys.');
    assert(numel(A.graspTimes) == numel(A.counts) && ...
        height(A.unitManifest) == size(A.counts{1}, 1), 'datareader:AreaPayload', 'Area units/times disagree.');
    assert(numel(A.binEdges) == numel(A.time)+1 && all(diff(A.binEdges) > 0) && ...
        all(abs((A.binEdges(1:end-1)+A.binEdges(2:end))/2-A.time) < 1e-9) && ...
        all(cellfun(@(x)size(x, 2) == numel(A.time), A.counts)), ...
        'datareader:Bins', 'All trials need the same explicitly centred bins.');
end
function V = makeView(A, ix, T, name, population)
    status = "blocked";
    if ~isempty(T)
        G = datareader.auditProvenance(T);
        status = G.provenance_status(G.analysis == "neural_cv");
    end
    V = struct('counts', {A.counts(ix)}, 'trialKeys', T.sample_id, 'time', A.time, ...
        'binEdges', A.binEdges, 'manifest', T, 'unitManifest', A.unitManifest, ...
        'ensembleView', name, 'comparisonPopulation', population, 'provenanceStatus', status);
end
