function entries = registry(name)
% REGISTRY Versioned metric definitions; optional backends are discoverable.
    names = ["cvPrediction", "sharedVariance", "trajectoryDispersion", "tangling", ...
        "effectiveDimensionality", "subspaceAlignment", "flowPredictability", ...
        "taskPhaseDecoding", "eventConvergence", "localFlowConsistency", ...
        "neighborhoodPreservation", "biasCorrectedPR", "dynamicalSimilarity", "trajectoryLength"];
    categories = ["embedding", "population", "geometry", "dynamics", "population", ...
        "comparison", "dynamics", "task", "dynamics", "dynamics", "embedding", "population", "comparison", "geometry"];
    statuses = ["adapted", "established", "proposed", "adapted", "established", "established", ...
        "proposed", "adapted", "proposed", "proposed", "adapted", "established", "established", "established"];
    directions = ["higherMoreAccuratePrediction", "higherSharedFraction", "higherMoreDispersion", ...
        "higherMoreTangling", "contextDependent", "higherSubspaceOverlap", ...
        "higherTransitionSkill", "higherTaskEpochAccuracy", "higherContraction", ...
        "higherDirectionalAgreement", "higherNeighborhoodPreservation", "contextDependent", ...
        "contextDependent", "higherPathLength"];
    units = ["dimensionless", "dimensionless", "geometryUnits", "s^-2", "dimensionless", ...
        "dimensionless", "dimensionless", "dimensionless", "logRatio", "cosine", ...
        "dimensionless", "dimensionless", "backendDefined", "geometryUnits"];
    refs = { ...
        ["https://doi.org/10.1152/jn.90941.2008", "https://arxiv.org/abs/2109.04463"], ...
        "https://doi.org/10.1152/jn.90941.2008", "specification section 5.3", ...
        "https://doi.org/10.1016/j.neuron.2018.01.004", "https://arxiv.org/abs/2509.26560", ...
        ["https://doi.org/10.1038/ncomms13239", "https://doi.org/10.1038/s41593-019-0555-4"], ...
        "https://arxiv.org/abs/2109.04463", "https://arxiv.org/abs/2109.04463", ...
        "specification section 6.3", "specification section 6.4", ...
        "https://scikit-learn.org/stable/modules/generated/sklearn.manifold.trustworthiness.html", ...
        ["https://arxiv.org/abs/2509.26560", "https://github.com/badooki/dimensionality"], ...
        "https://doi.org/10.52202/075280-1467", "sampled polygonal arc length"};
    invariants = ["No unconditional invariance; training, transformation and targets define the score", ...
        "Invariant to compatible latent reparameterization; observation gains must transform shared and private covariance", ...
        "Translation and orthogonal rotation; raw scales as abs(a), session-radius normalized is scale invariant", ...
        "Translation and orthogonal rotation; scale invariant with scaled epsilon; time dilation b gives b^-2", ...
        "Centred translation, orthogonal rotation and uniform scale; not arbitrary nonorthogonal transforms", ...
        "Latent basis changes preserving spans, common ambient rotation and scalar loading gain", ...
        "No unconditional invariance; horizon, features, fit and scoring scale are part of the estimand", ...
        "No unconditional invariance; labels, features, folds and regularization are part of the estimand", ...
        "No-floor contrast: translation, orthogonal rotation and uniform amplitude scale", ...
        "Translation, orthogonal rotation, positive time dilation and amplitude gain with co-transformed thresholds", ...
        "Backend disabled", "Backend disabled", "Backend disabled", ...
        "Translation and orthogonal rotation; raw scales as abs(a), normalized scale invariant; no extra dt"];
    req = {"canFitOnTrials canInferWithObservationMask", "hasLoadings hasPrivateCovariance hasLatentMarginalCovariance", ...
        "trajectories", "trajectories physicalTime", "trajectoriesOrCovariance", ...
        "hasLoadings matchedUnits", "trajectoriesOrRefittableModel", "taskEpochLabels", ...
        "commonGridTrajectories", "trajectories physicalTime", "pairedObservations", ...
        "pinnedReferenceBackend verifiedSamplingAssumptions", "pinnedDSABackend", "trajectories"};
    common = struct('Window', [-Inf Inf], 'Dimensions', [], 'ConditionID', "", 'PoolConditions', false, ...
        'Normalize', 'none', 'ReferenceRadius', struct(), 'Seed', 1, 'ChunkSize', 256, ...
        'MinCoverage', 1, 'Integration', 'rectangularBins', 'Derivative', 'central', ...
        'AdditionalSmoothingSeconds', 0, 'EvaluationScope', 'conditionalOnSuppliedEmbedding');
    records = cell(numel(names), 1);
    for j = 1:numel(names)
        p = common;
        switch names(j)
            case 'cvPrediction'
                p.Mode = 'nested';
                p.Method = 'PCA';
                p.DimensionGrid = 1:3;
                p.OuterFolds = 3;
                p.InnerFolds = 3;
                p.FoldMode = 'blocked';
                p.FoldID = [];
                p.FitOptions = struct();
                p.UseParallel = false;
                p.PredictiveDensity = true;
                p.Performance = struct();
                p.EvaluationScope = 'fullyCrossValidated';
            case 'sharedVariance'
                p.ObservationScale = 'analysis';
            case 'trajectoryDispersion'
                p.Normalize = 'sessionRadius';
                p.Template = 'leaveOneTrialOut';
            case 'tangling'
                p.Variant = 'crossTrialV1';
                p.CandidatePairs = 'crossTrial';
                p.TemporalExclusionSeconds = 0;
                p.Alpha = .1;
                p.AbsoluteEpsilon = [];
            case 'effectiveDimensionality'
                p.Target = 'latentOccupancy';
                p.BiasCorrection = 'none';
            case 'subspaceAlignment'
                p.Comparison = [];
                p.UnitMapping = table();
                p.RankPolicy = 'equalRank';
                p.ObservationScale = 'commonTransformed';
            case {'flowPredictability', 'taskPhaseDecoding'}
                p.Method = 'PCA';
                p.Dimension = 3;
                p.FitOptions = struct();
                p.OuterFolds = 3;
                p.InnerFolds = 3;
                p.FoldMode = 'blocked';
                p.FoldID = [];
                p.RidgeGrid = [0 .01 1];
                p.Weighting = 'equalTrial';
                if names(j) == "flowPredictability"
                    p.Mode = 'retrospectiveTransition';
                    p.HorizonsSeconds = [.02 .04 .1];
                    p.PredictionType = 'directHorizon';
                else
                    p.ClassNames = strings(0, 1);
                    p.Classifier = 'ridgeLeastSquares';
                end
            case 'eventConvergence'
                p.PreWindow = [];
                p.EventWindow = [];
                p.DispersionFloor = [];
                p.FloorRationale = "";
            case 'localFlowConsistency'
                p.K = 5;
                p.NeighborUnit = 'distinctTrial';
                p.NeighborBackend = 'sort';
                p.SpeedThreshold = 0;
                p.SpeedThresholdProvenance = 'numericalOnly';
                p.MaxRadius = Inf;
            case 'trajectoryLength'
                p.Normalize = 'none';
        end
        records{j} = struct('name', names(j), 'metricVersion', "1.0.0", 'category', categories(j), ...
            'description', names(j)+"; see docs/metrics/"+names(j)+".md", ...
            'requiredCapabilities', split(req{j}), ...
            'supportedCoordinateSystems', ["nativePosteriorMean", "orthonormalObservation", "explicitGeometry"], ...
            'defaultOptions', p, 'outputSchemaVersion', 1, 'units', units(j), ...
            'invariance', invariants(j), ...
            'interpretationDirection', directions(j), 'methodStatus', statuses(j), ...
            'references', string(refs{j}), 'implementationStatus', "implemented");
        if j >= 11 && j <= 13
            records{j}.implementationStatus = "notImplemented";
        end
    end
    entries = vertcat(records{:});
    % Observation-space benchmark is additive: legacy metric records/options
    % retain their order and definitions. This entry requires keyed raw counts.
    task = records{1};
    task.name = "taskReliability";
    task.category = "task";
    task.description = "Training-only observation-space event template and task signal";
    task.metricVersion = "1.0.0";
    task.requiredCapabilities = ["rawCounts";"trialManifest";"splitRegistry"];
    task.supportedCoordinateSystems = "nativeObservation";
    task.units = "dimensionless";
    task.methodStatus = "established";
    task.references = "docs/task_structure.md (observation-space task reliability contract)";
    task.invariance = "Common scalar gain preserves SSE ratio; energy retains scale; all scaling is training-only";
    task.interpretationDirection = "higherEventLockedPredictionOverConstant";
    task.defaultOptions = common;
    task.defaultOptions.PoolConditions = true;
    task.defaultOptions.EvaluationScope = 'fullyCrossValidated';
    task.defaultOptions.SplitRegistry = [];
    task.defaultOptions.TaskOptions = struct();
    entries(end+1) = task;
    names(end+1) = task.name;
    if nargin > 0
        ix = find(strcmpi(name, names));
        assert(isscalar(ix), 'metrics:Name', 'Unknown metric %s. Inspect metrics.registry().', name);
        entries = entries(ix);
    end
end
