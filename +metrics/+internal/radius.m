function out = radius(in, p)
% RADIUS Compute the weighted population radius for the selected trajectory points.
%   Return its value, reference identities, weights, and normalization rule.
    a = metrics.internal.points(in, p, false);
    keep = a.valid;
    Z = a.Z(keep, :);
    w = a.weight(keep);
    assert(~isempty(Z) && sum(w) > 0, 'metrics:Insufficient', 'No eligible points for radius.');
    w = w/sum(w);
    % Remove a common offset before centering to reduce cancellation.
    anchor = Z(1, :);
    Y = Z-anchor;
    mu = sum(Y.*w, 1);
    Y = Y-mu;
    scale = max(abs(Y), [], 'all');
    if scale == 0
        second = 0;
    else
        second = sum(w.*sum((Y/scale).^2, 2))*scale^2;
    end
    assert(isfinite(second), 'metrics:Numerical', 'Radius overflow: rescale coordinates explicitly.');
    out = struct('S', sqrt(second), 'S2', second, 'referenceIDs', a.pointID(keep), ...
        'weights', w, 'referenceWindow', p.Window, 'mean', anchor+mu, 'rule', 'equalTrial_rectangularBins_populationSecondMoment', ...
        'mode', p.Normalize, 'denominator', 1);
    switch p.Normalize
        case 'sessionRadius'
            out.denominator = out.S;
        case 'referenceRadius'
            ref = p.ReferenceRadius;
            assert(isstruct(ref) && all(isfield(ref, {'S', 'referenceIDs', 'referenceWindow'})), ...
                'metrics:Options', 'ReferenceRadius requires frozen S, referenceIDs and referenceWindow.');
            assert(isscalar(ref.S) && isfinite(ref.S) && ref.S > 0, 'metrics:Radius', 'degenerateRadius');
            out = ref;
            out.mode = p.Normalize;
            out.denominator = ref.S;
            out.S2 = ref.S^2;
    end
end
