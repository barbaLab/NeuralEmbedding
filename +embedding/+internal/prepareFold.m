function prepared = prepareFold(D, method, p, foldMeta)
% PREPAREFOLD Immutable, training-only observations for one fitting split.
%   prepared = embedding.internal.prepareFold(train,method,p,foldMeta)
%   validates counts, applies unit filters and learns means/scales only from
%   TRAIN. It never receives held-out trials. FOLDMETA records training
%   indices/IDs, grouping and split identity for cache provenance.
%
%   PREPARED contains the model skeleton, transformed trial cells Y, joined
%   observations y, raw training trials, numerical rank, full PCA loadings
%   and spectrum, compatibility parameters, CacheKey and retainedBytes.
%   Dimension and random seed are candidate settings, not preparation inputs.
%
%   With explicit FOLDMETA, the cache identity includes ordered raw counts,
%   preprocessing, unit IDs, group/split metadata, source and MATLAB version.
%   Empty metadata is used by an uncached public fit and avoids raw-data
%   hashing; its numerical rank decision retains MATLAB's reference rank().
%
%   Caches are value structs scoped to a fold/job. No persistent cross-fold
%   state exists. The caller bounds total retained bytes before using them.
%
%   See also embedding.internal.fitPrepared, foldPreparations.
    if nargin < 4
        foldMeta = struct();
    end
    p = embedding.options(p);
    D = datareader.trials(D);
    [names, capabilities] = embedding.methods();
    method = upper(validatestring(method, names));
    assert(capabilities.presmoothing(capabilities.method == method) || p.smoothWidthMs == 0, ...
        'embedding:Presmoothing', '%s requires unsmoothed counts; smoothWidthMs must be zero.', method);
    token = performance.recordStage('training fold preparation');  %#ok<NASGU>
    % Separate pooled firing rate from the fraction of trials above threshold.
    n = size(D{1}, 1);
    counts = cat(2, D{:});
    rates = cell2mat(cellfun(@(x) sum(x, 2) / (size(x, 2) * p.binWidthMs / 1000), ...
        D', 'UniformOutput', false));
    activeFraction = mean(rates >= p.minRateHz, 2);
    observedRate = sum(counts, 2) / (size(counts, 2) * p.binWidthMs / 1000);

    % Assess variance in the configured count-transform space.
    if strcmp(p.transform, 'sqrt')
        a = sqrt(counts);
    else
        a = counts;
    end

    % Retain variable units that meet both training-only activity criteria.
    v = var(a, 1, 2);
    mask = v > 0 & observedRate >= p.minRateHz & activeFraction >= p.minActiveTrialFraction;
    assert(any(mask), 'embedding:Rank', 'No nonconstant units remain.');

    % Keep external identities aligned with the original input rows.
    if isempty(p.unitIds)
        p.unitIds = string(1:n);
    end
    p.unitIds = string(p.unitIds(:));
    assert(numel(p.unitIds) == n && numel(unique(p.unitIds)) == n, ...
        'embedding:UnitIds', 'Unit IDs must be unique and match rows.');

    % Store training statistics so later trials use the same transformation.
    model = struct(...
        'schemaVersion', 2, ...
        'method', method, ...
        'options', p, ...
        'unitMask', mask, ...
        'inputUnitIds', p.unitIds, ...
        'unitIds', p.unitIds(mask), ...
        'mean', mean(a(mask, :), 2), ...
        'scale', ones(sum(mask), 1), ...
        'nTrainingTrials', numel(D), ...
        'nTrainingBins', size(counts, 2), ...
        'observedRateHz', observedRate, ...
        'activeTrialFraction', activeFraction, ...
        'matlabVersion', version, ...
        'fitTimeUTC', char(datetime('now', 'TimeZone', 'UTC')));

    if p.standardize
        model.scale = sqrt(v(mask));
    end

    % Check rank after applying the fitted transform to the training trials.
    Y = embedding.transform(D, model);
    y = cat(2, Y{:});
    model.observationMean = mean(y, 2);


    centered = y-model.observationMean;
    U = [];
    spectrum = [];
    if strcmp(method, 'PCA')
        [U, S, ~] = svd(centered, 'econ');
        singular = diag(S);
        tolerance = max(size(centered))*eps(max(singular));
        if isempty(fieldnames(foldMeta))
            numericalRank = rank(centered);  % uncached public fit retains the reference decision
        else
            numericalRank = sum(singular > tolerance);  % validated reuse within an explicit fold
        end
        spectrum = singular.^2/(size(y, 2)-1);
    else
        numericalRank = rank(centered);
    end
    parameters = embedding.internal.preparationParameters(p);
    % An empty foldMeta means an uncached public fit: avoid hashing raw counts
    % on every fit. Explicitly prepared folds carry a full provenance identity.
    key = "";
    if ~isempty(fieldnames(foldMeta))
        key = performance.hash({D, parameters, foldMeta, performance.sourceRevision(), version});
    end
    prepared = struct('schemaVersion', 1, 'method', method, 'parameters', parameters, ...
        'model', model, 'Y', {Y}, 'y', y, 'rawTrials', {D}, 'numericalRank', numericalRank, ...
        'pcaLoadings', U, 'spectrum', spectrum, 'foldMeta', foldMeta, 'CacheKey', key);
    info = whos('prepared');
    prepared.retainedBytes = info.bytes;
end

function prepared = foldPreparations(D, method, p, fold, groups, maxBytes)
% foldPreparations Bounded per-call caches, built only from each training split.
% Empty return deliberately falls back to uncached fits when the byte cap is
% reached. Failed preparations are reproduced as candidate errors.
    prepared = cell(max(fold), 1);
    retained = 0;
    if isempty(groups)
        groups = (1:numel(D))';
    end
    for f = 1:numel(prepared)
        ids = find(fold ~= f);
        try
            item = embedding.internal.prepareFold(D(ids), method, p, ...
                struct('validationFold', f, 'trainingIndices', ids, 'trainingGroups', groups(ids)));
            retained = retained+item.retainedBytes;
            if retained > maxBytes
                prepared = {};
                return
            end
            prepared{f} = item;
        catch ex
            prepared{f} = struct('PreparationError', ex.message, 'Identifier', ex.identifier);
        end
    end
end
