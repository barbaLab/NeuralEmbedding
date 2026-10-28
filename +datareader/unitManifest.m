function T = unitManifest(T)
% UNITMANIFEST Preserve native area/row identity and explicit tracking evidence.
%   Compound (area,unit_id) keys permit identical local IDs in two areas.
%   RFA/PM are canonicalized to RFA; AREA_ALIAS preserves source spelling.
    assert(istable(T) && all(ismember(["animal_id", "session_id", "unit_id", "area", "source_row"], ...
        string(T.Properties.VariableNames))), 'datareader:UnitManifest', 'Missing unit identity/row columns.');
    n = height(T);
    for f = ["animal_id", "session_id", "unit_id", "area"]
        T.(f) = string(T.(f));
        assert(iscolumn(T.(f)) && all(~ismissing(T.(f)) & strlength(T.(f)) > 0), ...
            'datareader:UnitManifest', 'Malformed unit %s.', f);
    end
    if ~ismember('area_alias', T.Properties.VariableNames)
        T.area_alias = T.area;
    end
    T.area = upper(strtrim(T.area));
    T.area(T.area == "PM") = "RFA";
    assert(all(ismember(T.area, ["RFA", "S1", "UNKNOWN"])), 'datareader:Area', ...
        'Use RFA/PM or S1; explicitly excluded unassigned rows may use UNKNOWN.');
    validateattributes(T.source_row, {'numeric'}, {'column', 'integer', 'positive', 'finite'});
    T.compound_unit_id = T.area+":"+T.unit_id;
    keys = T.animal_id+"/"+T.session_id+"/"+T.compound_unit_id;
    assert(numel(unique(keys)) == n, 'datareader:DuplicateUnit', 'Duplicate compound unit key.');
    defaults = struct('longitudinal_unit_id', repmat("", n, 1), ...
        'tracking_verified', repmat("unknown", n, 1), 'tracking_evidence', repmat("", n, 1), ...
        'qc_valid', true(n, 1), 'qc_evidence', repmat("not independently audited", n, 1), ...
        'excluded_reason', repmat("", n, 1), 'source_channel', nan(n, 1), 'source_cluster', nan(n, 1));
    for f = string(fieldnames(defaults))'
        if ~ismember(f, string(T.Properties.VariableNames))
            T.(f) = defaults.(f);
        end
    end
    T.longitudinal_unit_id = string(T.longitudinal_unit_id);
    T.tracking_verified = lower(string(T.tracking_verified));
    T.tracking_evidence = string(T.tracking_evidence);
    assert(all(ismember(T.tracking_verified, ["true", "false", "unknown"])) && ...
        all(strlength(T.longitudinal_unit_id(T.tracking_verified == "true")) > 0 & ...
        strlength(T.tracking_evidence(T.tracking_verified == "true")) > 0), ...
        'datareader:Tracking', 'Verified longitudinal IDs require an evidence source.');
    assert(islogical(T.qc_valid) && iscolumn(T.qc_valid), 'datareader:QC', ...
        'QC flags must be an explicit logical column.');
    assert(all(~T.qc_valid(T.area == "UNKNOWN")) && ...
        all(strlength(string(T.excluded_reason(T.area == "UNKNOWN"))) > 0), ...
        'datareader:Area', 'Unassigned rows require an explicit QC exclusion and reason.');
    scope = T.animal_id+"/"+T.session_id;
    for s = unique(scope)'
        z = scope == s;
        native = T.area(z)+":"+string(T.source_row(z));
        assert(numel(unique(native)) == sum(z), 'datareader:DuplicateUnit', ...
            'Duplicate native source row within an area.');
        z = z & T.tracking_verified == "true";
        ids = T.area(z)+":"+T.longitudinal_unit_id(z);
        assert(numel(unique(ids)) == numel(ids), 'datareader:Tracking', ...
            'Duplicate longitudinal IDs within an area.');
    end
end
