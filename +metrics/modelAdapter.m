function a = modelAdapter(model)
% MODELADAPTER Explicit capability contract; native parameters C,R,K0 agree.
    cap = struct('hasObservationModel', false, 'hasLoadings', false, 'hasPrivateCovariance', false, ...
        'hasLatentMarginalCovariance', false, 'canFitOnTrials', false, ...
        'canInferWithObservationMask', false, 'canEvaluatePredictiveDensity', false, ...
        'canTransformNewTrials', false, 'canInferCausally', false, 'canMapToObservationGeometry', false);
    a = struct('capabilities', cap, 'C', [], 'R', [], 'K0', [], 'unitIDs', strings(0, 1), ...
        'scale', [], 'observationTransform', 'unspecified', 'parameterCoordinates', 'native', ...
        'latentTransform', [], 'fitHash', performance.hash(model, FieldOrder="asGiven"), ...
        'sharedLoadingConstraintID', "");
    if isempty(model)
        return;
    end
    if isfield(model, 'schemaVersion') && model.schemaVersion == 2 && ...
            isfield(model, 'method') && startsWith(model.method, 'GPFA_')
        assert(ismember(string(model.method), string(embedding.methods())), ...
            'metrics:Unsupported', 'Unknown GPFA backend.');
        a.C = model.loadings;
        a.scale = model.scale;
        a.unitIDs = model.unitIds;
        a.observationTransform = model.options.transform;
        a.latentTransform = model.orthTransform;
        a.capabilities.hasLoadings = true;
        a.capabilities.canFitOnTrials = true;
        a.capabilities.canMapToObservationGeometry = true;
        a.capabilities.canTransformNewTrials = ~strcmp(model.method, 'GPFA_MGPLVM');
        if strcmp(model.method, 'GPFA_BLOCKINV')
            a.R = model.params.R;
            a.K0 = eye(size(a.C, 2));
            a.capabilities.hasObservationModel = true;
            a.capabilities.hasPrivateCovariance = true;
            a.capabilities.hasLatentMarginalCovariance = true;
            a.capabilities.canInferWithObservationMask = true;
        end
        % Bayesian posterior-mean loadings alone do not define shared
        % covariance. Do not claim those metrics without loading uncertainty.
    elseif isfield(model, 'schemaVersion') && model.schemaVersion == 2 && isfield(model, 'method')
        assert(ismember(string(model.method), ["PCA", "FA", "GPFA"]), 'metrics:Unsupported', ...
            'Unknown model backend.');
        a.C = model.loadings;
        a.scale = model.scale;
        a.unitIDs = model.unitIds;
        a.observationTransform = model.options.transform;
        a.latentTransform = model.orthTransform;
        a.capabilities.hasLoadings = true;
        a.capabilities.canFitOnTrials = true;
        a.capabilities.canInferWithObservationMask = true;
        a.capabilities.canTransformNewTrials = true;
        a.capabilities.canInferCausally = true;  % fixed-model PREFIX inference; never full-trial smoothing
        a.capabilities.canMapToObservationGeometry = true;
        if ~strcmp(model.method, 'PCA')
            a.R = model.params.R;
            a.K0 = eye(size(a.C, 2));
            % FA prior is I. Vendored GPFA RBF diagonal is (1-eps)+eps=1.
            if strcmp(model.method, 'GPFA')
                assert(strcmp(model.params.covType, 'rbf'), 'metrics:Unsupported', ...
                    'K0 contract currently supports RBF GPFA.');
            end
            a.capabilities.hasObservationModel = true;
            a.capabilities.hasPrivateCovariance = true;
            a.capabilities.hasLatentMarginalCovariance = true;
            a.capabilities.canEvaluatePredictiveDensity = true;
        end
    elseif all(isfield(model, {'C', 'R', 'K0', 'unitIDs', 'parameterCoordinates', ...
        'covarianceCoordinates', 'observationTransform'}))
        assert(strcmp(model.parameterCoordinates, model.covarianceCoordinates), ...
            'metrics:Coordinates', 'Loadings and latent covariance use incompatible coordinates.');
        a.C = model.C;
        a.R = model.R;
        a.K0 = model.K0;
        a.unitIDs = string(model.unitIDs(:));
        a.scale = ones(size(a.C, 1), 1);
        if isfield(model, 'scale')
            a.scale = model.scale;
        end
        a.observationTransform = model.observationTransform;
        a.parameterCoordinates = model.parameterCoordinates;
        a.capabilities.hasObservationModel = true;
        a.capabilities.hasLoadings = true;
        a.capabilities.hasPrivateCovariance = true;
        a.capabilities.hasLatentMarginalCovariance = true;
        a.capabilities.canMapToObservationGeometry = true;
    else
        return;
    end
    a.scale = a.scale(:);
    a.unitIDs = a.unitIDs(:);
    assert(size(a.C, 1) == numel(a.unitIDs) && all(isfinite(a.C), 'all') && ...
        numel(a.scale) == size(a.C, ...
            1) && all(isfinite(a.scale) & a.scale > 0), 'metrics:Numerical', 'Invalid observation model dimensions/scales.');
    if a.capabilities.hasLatentMarginalCovariance
        assert(isequal(size(a.K0), [size(a.C, 2) size(a.C, 2)]) && isequal(size(a.R), [size(a.C, 1) size(a.C, 1)]), ...
            'metrics:Coordinates', 'Incompatible covariance dimensions.');
    end
    if isfield(model, 'sharedLoadingConstraintID')
        a.sharedLoadingConstraintID = string(model.sharedLoadingConstraintID);
    end
end
