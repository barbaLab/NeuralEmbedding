function [E, W, VarExplained] = findEmbedding(obj, type, projectOnly)
% FINDEMBEDDING Fit or infer using saved PCA/FA/GPFA models and count trials.
% Retired multiset/identity/nonlinear paths are archived under deprecated/.
    if nargin < 3
        projectOnly = false;
    end
    assert(isscalar(obj), 'embedding:Population', 'Fit one population object at a time.');
    assert(any(strcmpi(type, {'PCA', 'SmoothPCA', 'FA', 'GPFA'})), ...
        'embedding:UnsupportedMethod', 'Supported methods are PCA, FA and GPFA. See deprecated/README.md for retired APIs.');
    if strcmpi(type, 'SmoothPCA')
        type = 'PCA';
    end
    type = upper(string(type));
    assert(obj.postkern == 0, 'embedding:PostSmoothing', ...
        'Post-smoothing is disabled for quantitative embeddings.');
    masks = obj.tMask(obj.cMask);
    for j = 1:numel(masks)
        ix = find(masks{j});
        assert(numel(ix) >= 2 && all(diff(ix) == 1), 'embedding:TimeMask', 'Use a contiguous interval per trial.');
    end
    D = obj.P;
    areaMasks = obj.aMask;
    slots = find(ismember(obj.UArea, obj.aMask_));
    E = cell(size(D));
    W = cell(1, size(D, 2));
    VarExplained = cell(size(W));
    for j = 1:size(D, 2)
        if projectOnly
            model = obj.Models_{slots(j)};
            assert(~isempty(model) && model.method == type, 'embedding:Model', 'No compatible fitted model.');
            assert(abs(model.options.binWidthMs-obj.BinWidth) < 1e-8, 'embedding:BinWidth', ...
                'Refit after changing bin width.');
        else
            controlled = {'dimension', 'binWidthMs', 'transform', 'standardize', 'smoothWidthMs', ...
                'minRateHz', 'minActiveTrialFraction', 'unitIds'};
            assert(isempty(intersect(fieldnames(obj.FitOptions), controlled)), ...
                'embedding:ObjectOptions', 'Use constructor fitOptions or object controls for dimension/binning/preprocessing; FitOptions stores solver settings only.');
            p = embedding.options(obj.FitOptions);
            p.dimension = obj.NumPC;
            p.binWidthMs = obj.BinWidth;
            p.transform = 'none';
            if obj.useSqrt
                p.transform = 'sqrt';
            end
            p.standardize = obj.zscore;
            p.smoothWidthMs = 0;
            if type == "PCA"
                p.smoothWidthMs = obj.PreKern;
            end
            p.minRateHz = obj.FRateLim;
            p.minActiveTrialFraction = obj.acceptanceRatio;
            p.unitIds = obj.UnitIds(areaMasks(:, j));
            model = embedding.fit(D(:, j), type, p);
            trialIDs = obj.TrialIds(obj.cMask);
            if isempty(trialIDs)
                trialIDs = "row"+string(find(obj.cMask));
            end
            if isfield(obj.Meta, 'MetricMetadata') && isfield(obj.Meta.MetricMetadata, 'TrialID')
                ids = string(obj.Meta.MetricMetadata.TrialID);
                assert(numel(ids) == obj.nTrial, 'metrics:IDs', ...
                    'MetricMetadata.TrialID must describe every object trial.');
                trialIDs = ids(obj.cMask);
            end
            model.trainingTrialIDs = trialIDs(:);
            obj.invalidateDerivedState(obj.UArea(slots(j)), "descriptive fit recomputed");
            obj.AttachedModelProvenance_{slots(j)} = [];
            obj.Models_{slots(j)} = model;
        end
        inferenceD = D(:, j);
        if obj.Reproject
            inferenceD = cellfun(@(x)x(areaMasks(:, j), :), obj.P_(obj.cMask), 'UniformOutput', false);
        end
        result = embedding.infer(model, inferenceD, [], obj.UnitIds(areaMasks(:, j)));
        E(:, j) = result.latent;
        weights = zeros(model.options.dimension, sum(areaMasks(:, j)));
        weights(:, model.unitMask) = model.orthLoadings';
        W{j} = weights;
        obj.W_{slots(j)} = weights;
        obj.Winv_{slots(j)} = weights';
        obj.E_(obj.cMask, slots(j)) = result.latent;
        VarExplained{j} = model.cumulativeVariance;
    end
    obj.currentEmbeddingMethod = type;
end
