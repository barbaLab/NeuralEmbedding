function r = subspaceAlignment(in, p, r)
    assert(isempty(p.Dimensions), 'metrics:Options', ...
        'Subspace rank belongs to the fitted loading model; refit the desired rank rather than selecting trajectory columns.');
    assert(~isempty(p.Comparison), 'metrics:Options', 'Supply Comparison as a second canonical metric input.');
    other = metrics.internal.validateInput(p.Comparison);
    a = metrics.modelAdapter(in.model);
    b = metrics.modelAdapter(other.model);
    assert(a.capabilities.hasLoadings && b.capabilities.hasLoadings, 'metrics:Unsupported', ...
        'Both models must expose loading spans.');
    assert(isequal(unique(string({in.trials.AnimalID})), unique(string({other.trials.AnimalID}))), ...
        'metrics:UnitMapping', 'Integer/unit ID equality across animals does not establish matching.');
    assert(strcmp(a.observationTransform, b.observationTransform), 'metrics:Coordinates', ...
        'Different nonlinear observation transforms are not a common feature metric.');
    if isempty(p.UnitMapping)
        assert(isfield(in.metadata, 'unitMatchingValidated') && in.metadata.unitMatchingValidated && ...
            isfield(other.metadata, 'unitMatchingValidated') && other.metadata.unitMatchingValidated, ...
            'metrics:UnitMapping', 'Supply a verified UnitMapping or explicit trusted matching metadata.');
        assert(numel(a.unitIDs) == numel(b.unitIDs) && all(ismember(a.unitIDs, b.unitIDs)), ...
            'metrics:UnitMapping', 'Retained features differ; provide an explicit common-feature mapping.');
        id1 = a.unitIDs;
        id2 = id1;
    else
        map = p.UnitMapping;
        assert(istable(map) && all(ismember({'UnitID1', 'UnitID2'}, map.Properties.VariableNames)), ...
            'metrics:UnitMapping', 'Mapping requires UnitID1 and UnitID2 columns.');
        id1 = string(map.UnitID1);
        id2 = string(map.UnitID2);
    end
    assert(numel(unique(id1)) == numel(id1) && numel(unique(id2)) == numel(id2), 'metrics:UnitMapping', ...
        'Mapping must be one-to-one.');
    [ok1, ix] = ismember(id1, a.unitIDs);
    [ok2, jx] = ismember(id2, b.unitIDs);
    assert(all(ok1 & ok2), 'metrics:UnitMapping', 'Mapped units missing from a fitted model.');
    A = a.C(ix, :);
    B = b.C(jx, :);
    r.counts.units = numel(id1);
    if strcmp(p.ObservationScale, 'commonTransformed')
        A = A.*a.scale(ix);
        B = B.*b.scale(jx);
    else
        assert(strcmp(p.ObservationScale, 'analysis') && isequal(a.scale(ix), b.scale(jx)), ...
            'metrics:Coordinates', 'Analysis scales must match; use commonTransformed to undo fitted affine scaling.');
    end
    [U, S, ~] = svd(A, 'econ');
    [V, T, ~] = svd(B, 'econ');
    da = rank(A);
    db = rank(B);
    assert(da > 0 && db > 0, 'metrics:Insufficient', 'Loading span has zero numerical rank.');
    U = U(:, 1:da);
    V = V(:, 1:db);
    sigma = svd(U'*V);
    assert(all(sigma <= 1+1e-10), 'metrics:Numerical', 'Invalid principal-angle cosine.');
    sigma = min(1, max(0, sigma));
    cross = sum(sigma.^2);
    projector2 = .5*(da+db-2*cross);
    if strcmp(p.RankPolicy, 'equalRank')
        assert(da == db, 'metrics:Insufficient', 'Ranks differ; choose unequalRank explicitly.');
    else
        assert(strcmp(p.RankPolicy, 'unequalRank'), 'metrics:Options', 'Unknown rank policy.');
    end
    r.estimates = struct('rank1', da, 'rank2', db, 'anglesRadians', acos(sigma), 'anglesDegrees', acosd(sigma), ...
        'directionalOverlap1', cross/da, 'directionalOverlap2', cross/db, 'projectorDistanceSquared', max(0, projector2), ...
        'chordalDistanceSquared', NaN, 'normalizedChordalDistance', NaN, 'matchedUnitIDs1', id1, ...
        'matchedUnitIDs2', id2, 'singularValues1', diag(S), 'singularValues2', diag(T), ...
        'structurallyConstrained', strlength(a.sharedLoadingConstraintID) > 0 && a.sharedLoadingConstraintID == b.sharedLoadingConstraintID);
    if da == db
        r.estimates.chordalDistanceSquared = max(0, da-cross);
        r.estimates.normalizedChordalDistance = sqrt(max(0, da-cross)/da);
        r = metrics.internal.finish(r, cross/da, 'unweightedPrincipalAngleOverlap');
    else
        r = metrics.internal.finish(r, sqrt(max(0, projector2)), 'projectorDistance');
        r.units = "projectorDistance";
    end
    if r.estimates.structurallyConstrained
        r.warnings(end+1) = struct('code', "sharedLoadingConstraint", 'message', ...
            "Loading equality is imposed by the model and is not empirical stability evidence.");
    end
end
