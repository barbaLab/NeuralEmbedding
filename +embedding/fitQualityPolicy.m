function policy = fitQualityPolicy(spec)
% FITQUALITYPOLICY Versioned thresholds for embedding.fitQuality and CV gating.
%   POLICY = embedding.fitQualityPolicy() returns "default-v1".
%   POLICY = embedding.fitQualityPolicy("none") disables quality assessment
%   and gating, which reproduces the behaviour before quality checks existed.
%   POLICY = embedding.fitQualityPolicy(S) starts from "default-v1" and
%   overrides the fields present in the scalar struct S. Unknown fields are
%   rejected. An overridden policy is named "custom" unless S.name is given.
%
%   Every quality record stores the policy it was judged under. Thresholds
%   are data, so an analysis can fix them in a decision record before any
%   model is fitted. Quality criteria are blind to task structure, outcome,
%   phase and behaviour by construction: none of these enter any check.
%
%   default-v1 thresholds are PROVISIONAL until calibrated on the synthetic
%   pathology fixtures (docs/methods/fit-quality.md). They must not be tuned
%   to reproduce a desired biological result.
%
%   Fields
%     name, version, provisional, enabled
%     gateCV            every CV fold of a dimension must pass quality
%     gateMetrics       metrics.evaluate refuses models whose quality flags
%     minTimescaleBins  Q1: GP timescale below this many bins flags
%     maxTimescaleWindowFraction  Q1: timescale above this fraction of the
%                       shortest trial flags
%     maxRoughness      Q2: empirical latent roughness above this flags
%     minParticipationUnits, maxTopUnitShare  Q3: loading concentration
%     maxFloorUnitFraction  Q4: fraction of units at the private-variance floor
%     minLatentShare    Q5: shared-variance share of a native latent
%     minTrials, minUnitsPerLatent  Q8: support
%     minFoldAgreement  Q9: mean squared principal-angle cosine between the
%                       full-data fit and every CV fold model
%     refit             struct: maxAttempts, seedStride, allowTimescaleFloor,
%                       stopAtFirstPass (see embedding.fitWithQuality)
%
%   See also embedding.fitQuality, embedding.fitWithQuality, embedding.cvGate.
    if nargin < 1
        spec = "default-v1";
    end
    base = struct('name', "default-v1", 'version', "1", 'provisional', true, ...
        'enabled', true, 'gateCV', true, 'gateMetrics', true, ...
        'minTimescaleBins', 2, 'maxTimescaleWindowFraction', 1, ...
        'maxRoughness', .3, 'minParticipationUnits', 3, 'maxTopUnitShare', .5, ...
        'maxFloorUnitFraction', .05, 'minLatentShare', .01, ...
        'minTrials', 20, 'minUnitsPerLatent', 3, 'minFoldAgreement', .8, ...
        'refit', struct('maxAttempts', 4, 'seedStride', 1000, ...
            'allowTimescaleFloor', true, 'stopAtFirstPass', true));
    if isstruct(spec)
        assert(isscalar(spec), 'embedding:QualityPolicy', 'A policy override must be a scalar struct.');
        if isfield(spec, 'schemaVersion') && isfield(spec, 'policy')
            error('embedding:QualityPolicy', 'Pass a policy, not a quality record.');
        end
        unknown = setdiff(fieldnames(spec), fieldnames(base));
        assert(isempty(unknown), 'embedding:QualityPolicy', ...
            'Unknown quality policy fields: %s', strjoin(unknown, ', '));
        policy = base;
        policy.name = "custom";
        for f = string(fieldnames(spec))'
            if f == "refit"
                policy.refit = mergeRefit(base.refit, spec.refit);
            else
                policy.(f) = spec.(f);
            end
        end
    else
        name = string(spec);
        assert(isscalar(name), 'embedding:QualityPolicy', 'Name one policy.');
        switch name
            case "default-v1"
                policy = base;
            case "none"
                policy = base;
                policy.name = "none";
                policy.enabled = false;
                policy.gateCV = false;
                policy.gateMetrics = false;
                policy.refit.maxAttempts = 1;
            otherwise
                error('embedding:QualityPolicy', 'Unknown quality policy "%s".', name);
        end
    end
    validate(policy);
end

function refit = mergeRefit(base, spec)
% mergeRefit Override refit settings field by field.
    assert(isstruct(spec) && isscalar(spec), 'embedding:QualityPolicy', 'refit must be a scalar struct.');
    unknown = setdiff(fieldnames(spec), fieldnames(base));
    assert(isempty(unknown), 'embedding:QualityPolicy', ...
        'Unknown refit fields: %s', strjoin(unknown, ', '));
    refit = base;
    for f = string(fieldnames(spec))'
        refit.(f) = spec.(f);
    end
end

function validate(policy)
% validate Reject thresholds that cannot be interpreted.
    for f = ["enabled", "gateCV", "gateMetrics", "provisional"]
        validateattributes(policy.(f), {'logical', 'numeric'}, {'scalar', 'binary'});
    end
    validateattributes(policy.minTimescaleBins, {'numeric'}, {'scalar', 'nonnegative', 'finite'});
    validateattributes(policy.maxTimescaleWindowFraction, {'numeric'}, {'scalar', 'positive'});
    validateattributes(policy.maxRoughness, {'numeric'}, {'scalar', '>', 0, '<=', 2});
    validateattributes(policy.minParticipationUnits, {'numeric'}, {'scalar', '>=', 1});
    validateattributes(policy.maxTopUnitShare, {'numeric'}, {'scalar', '>', 0, '<=', 1});
    validateattributes(policy.maxFloorUnitFraction, {'numeric'}, {'scalar', '>=', 0, '<=', 1});
    validateattributes(policy.minLatentShare, {'numeric'}, {'scalar', '>=', 0, '<', 1});
    validateattributes(policy.minTrials, {'numeric'}, {'scalar', 'integer', 'nonnegative'});
    validateattributes(policy.minUnitsPerLatent, {'numeric'}, {'scalar', 'nonnegative'});
    validateattributes(policy.minFoldAgreement, {'numeric'}, {'scalar', '>=', 0, '<=', 1});
    validateattributes(policy.refit.maxAttempts, {'numeric'}, {'scalar', 'integer', 'positive'});
    validateattributes(policy.refit.seedStride, {'numeric'}, {'scalar', 'integer', 'positive'});
    validateattributes(policy.refit.allowTimescaleFloor, {'logical', 'numeric'}, {'scalar', 'binary'});
    validateattributes(policy.refit.stopAtFirstPass, {'logical', 'numeric'}, {'scalar', 'binary'});
    assert(isscalar(string(policy.name)) && isscalar(string(policy.version)), ...
        'embedding:QualityPolicy', 'Policy name and version must be scalar text.');
end
