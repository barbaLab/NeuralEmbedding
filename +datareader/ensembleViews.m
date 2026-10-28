function [views, audit, maximal] = ensembleViews(rfa, s1, manifest, options)
% ENSEMBLEVIEWS Align simultaneous populations by manifest source keys.
%   [views,audit,maximal] = datareader.ensembleViews(rfa,s1,T,options)
%   Each area payload contains counts (units x bins trial cells), trialKeys,
%   time, binEdges, alignmentEvent, graspTimes, and unitManifest. Row order
%   is irrelevant: the manifest links each physical sample to each area key.
%   VIEWS are on sorted common eligible keys; MAXIMAL are separate area-only
%   coverage populations and must not be directly subtracted from JOINT.
%
%   Unknown identity/synchrony can run only with AllowProvisional=true.
%   Explicitly false synchrony, mismatched grids/events or duplicate keys
%   are never repaired by zero filling or by array-row pairing.
    if nargin < 4
        options = struct();
    end
    allow = false;
    if isfield(options, 'AllowProvisional')
        allow = options.AllowProvisional;
    end
    T = datareader.trialManifest(manifest);
    assert(numel(unique(T.animal_id+"/"+T.session_id)) == 1, 'datareader:Session', 'Align one session at a time.');
    rfa = checkArea(rfa, "RFA");
    s1 = checkArea(s1, "S1");
    S = sortrows(T(T.selected_for_neural, :), 'sample_id');
    % Pair trials by recorded source keys, never by their saved row positions.
    [hasR, ri] = ismember(S.rfa_source_trial_key, rfa.trialKeys);
    [hasS, si] = ismember(S.s1_source_trial_key, s1.trialKeys);
    hasR = hasR & strlength(S.rfa_source_trial_key) > 0;
    hasS = hasS & strlength(S.s1_source_trial_key) > 0;
    audit = S(:, {'animal_id', 'session_id', 'sample_id', 'original_trial_id', 'trial_outcome'});
    audit.has_rfa = hasR;
    audit.has_s1 = hasS;
    audit.common = hasR & hasS;
    audit.reason = repmat("", height(S), 1);
    audit.reason(~hasR) = "UNMATCHED_RFA_TRIAL";
    audit.reason(~hasS) = audit.reason(~hasS)+";UNMATCHED_S1_TRIAL";
    % Preserve area-only coverage separately from the common comparison population.
    maximal = {makeView(rfa, ri(hasR), S(hasR, :), "RFA", "MAXIMAL_COVERAGE"); ...
        makeView(s1, si(hasS), S(hasS, :), "S1", "MAXIMAL_COVERAGE")};
    common = hasR & hasS;
    C = S(common, :);
    ri = ri(common);
    si = si(common);
    views = {};
    if isempty(C)
        return;
    end
    assert(isequal(rfa.time, s1.time) && isequal(rfa.binEdges, s1.binEdges) && ...
        rfa.alignmentEvent == s1.alignmentEvent, 'datareader:Synchronization', 'Area grids/alignment events differ.');
    if any(C.sync_verified == "false")
        error('datareader:Synchronization', 'Simultaneity is explicitly false.');
    end
    gr = rfa.graspTimes(ri);
    gs = s1.graspTimes(si);
    assert(~any(isfinite(gr) ~= isfinite(gs)) && all(abs(gr(isfinite(gr))-gs(isfinite(gs))) < 1e-9), ...
        'datareader:Synchronization', 'Area grasp timestamps differ.');
    verified = C.sync_verified == "true";
    assert(all(isfinite(gr(verified))) && all(abs(gr(verified)-C.grasp_time(verified)) < 1e-9), ...
        'datareader:Synchronization', 'Verified synchrony requires matching manifest/area grasp times.');
    for j = find(verified)'
        assert(numel(C.bin_edges{j}) == numel(rfa.binEdges) && ...
            all(abs(double(C.bin_edges{j}(:))-rfa.binEdges(:)) < 1e-9) && ...
            C.alignment_event(j) == rfa.alignmentEvent, ...
            'datareader:Synchronization', 'Verified manifest bin/event metadata disagree.');
    end
    R = makeView(rfa, ri, C, "RFA", "COMMON_TRIALS");
    B = makeView(s1, si, C, "S1", "COMMON_TRIALS");
    assert(all(R.unitManifest.animal_id == C.animal_id(1) & R.unitManifest.session_id == C.session_id(1)) && ...
        all(B.unitManifest.animal_id == C.animal_id(1) & B.unitManifest.session_id == C.session_id(1)), ...
        'datareader:Session', 'Unit and trial session identities disagree.');
    gate = datareader.auditProvenance(C, [R.unitManifest;B.unitManifest]);
    status = gate.provenance_status(gate.analysis == "joint");
    views = {R;B};
    if status == "blocked" || (status ~= "validated" && ~allow)
        audit.reason(common) = audit.reason(common)+";JOINT_PROVENANCE_"+upper(status);
        return;
    end
    assert(any(R.unitManifest.qc_valid) && any(B.unitManifest.qc_valid), ...
        'datareader:JointUnits', 'Both areas require at least one QC-eligible unit.');
    J = R;
    J.ensembleView = "RFA_S1_JOINT";
    J.unitManifest = [R.unitManifest;B.unitManifest];
    J.counts = cellfun(@(x, y)[x;y], R.counts, B.counts, 'UniformOutput', false);
    J.provenanceStatus = status;
    views{3, 1} = J;
end
function A = checkArea(A, area)
    required = {'counts', 'trialKeys', 'time', 'binEdges', 'alignmentEvent', 'graspTimes', 'unitManifest'};
    assert(isstruct(A) && all(isfield(A, required)), 'datareader:AreaPayload', 'Incomplete area payload.');
    A.counts = datareader.trials(A.counts);
    A.trialKeys = string(A.trialKeys(:));
    A.time = double(A.time(:)');
    A.binEdges = double(A.binEdges(:)');
    A.alignmentEvent = string(A.alignmentEvent);
    A.graspTimes = double(A.graspTimes(:));
    A.unitManifest = datareader.unitManifest(A.unitManifest);
    assert(numel(A.trialKeys) == numel(A.counts) && numel(unique(A.trialKeys)) == numel(A.trialKeys) && ...
        all(~ismissing(A.trialKeys) & strlength(A.trialKeys) > 0), 'datareader:DuplicateTrial', 'Invalid/duplicate area trial keys.');
    assert(numel(A.graspTimes) == numel(A.counts) && all(A.unitManifest.area == area) && ...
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
