function s = legacySession(s, options)
% LEGACYSESSION Attach honest manifests to an existing normalized session.
%   This adapter preserves counts, saved trial IDs and full stored coverage.
%   OUTCOMES must be explicitly supplied by the study adapter. Saved row IDs
%   are labelled stored:* and do not become verified physical identities.
%   Existing authoritative trialManifest/unitManifest fields take priority.
    if nargin < 2
        options = struct();
    end
    if isfield(s, 'trialManifest') && ~isempty(s.trialManifest) && ...
        isfield(s, 'unitManifest') && ~isempty(s.unitManifest)
        s.trialManifest = datareader.trialManifest(s.trialManifest);
        s.unitManifest = datareader.unitManifest(s.unitManifest);
        return;
    end
    D = datareader.trials(s.counts);
    n = numel(D);
    nu = size(D{1}, 1);
    assert(isfield(options, 'Outcomes') && numel(options.Outcomes) == n, ...
        'datareader:Outcome', 'Supply an explicit study-specific outcome mapping.');
    keys = "stored:"+string(s.trialIds(:));
    T = table(repmat(string(s.animal), n, 1), repmat(string(s.session), n, 1), ...
        repmat(string(s.phase), n, 1), keys, keys, string(options.Outcomes(:)), true(n, 1), (1:n)', ...
        'VariableNames', {'animal_id', 'session_id', 'phase', 'original_trial_id', 'trial_group_id', ...
        'trial_outcome', 'selected_for_neural', 'source_index'});
    % Every area occupies rows of the same saved trial matrix, so all share the keys.
    labels = string(s.area(:));
    for area = unique(upper(strtrim(labels(~ismissing(labels) & strlength(strtrim(labels)) > 0))))'
        T.(datareader.areaKeyColumn(area)) = keys;
    end
    T.selection_reason = repmat("Stored grasp-aligned tensor; acquisition eligibility not re-audited", n, 1);
    T.source = repmat("normalized legacy session: saved row indices only", n, 1);
    T.sync_evidence = repmat("Areas occupy rows of the same saved trial matrix; original event mapping unavailable", n, 1);
    T = datareader.trialManifest(T);
    U = table(repmat(string(s.animal), nu, 1), repmat(string(s.session), nu, 1), ...
        string(s.unitIds(:)), string(s.area(:)), (1:nu)', ...
        'VariableNames', {'animal_id', 'session_id', 'unit_id', 'area', 'source_row'});
    % Preserve unassigned source rows in the full unit manifest, without
    % guessing their area from another session or discarding them invisibly.
    unknown = ismissing(U.area) | strlength(strtrim(U.area)) == 0;
    U.area_alias = U.area;
    U.area(unknown) = "UNKNOWN";
    U.qc_valid = ~unknown;
    U.excluded_reason = repmat("", nu, 1);
    U.excluded_reason(unknown) = "SOURCE_AREA_UNASSIGNED";
    U = datareader.unitManifest(U);
    if isfield(options, 'TrackingEvidence') && strlength(string(options.TrackingEvidence)) > 0
        U.longitudinal_unit_id = U.unit_id;
        U.tracking_verified(:) = "true";
        U.tracking_evidence(:) = string(options.TrackingEvidence);
    end
    s.trialManifest = T;
    s.unitManifest = datareader.unitManifest(U);
end
