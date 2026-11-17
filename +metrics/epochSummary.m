function out = epochSummary(model, inference, counts, times, events, epoch)
% EPOCHSUMMARY Held-out geometry and representation quality in a frozen model.
%   Covariance capture uses target-epoch centering in training-normalized
%   observation space. Reconstruction is in transformed count units. These
%   descriptive trial summaries do not treat trials as biological replicates.
    out = struct('epoch', epoch, 'status', "computed", 'reason', "", ...
        'intervals', {{}}, 'extent', [], 'length', [], 'reconstructionMSE', NaN, ...
        'varianceCapture', NaN, 'dimensionMatchedCapture', NaN, ...
        'scaling', "unwhitened orthogonal observation coordinates", ...
        'inference', "offline; GPFA conditions on the complete inference interval");
    if strcmp(model.method, 'GPFA_MGPLVM')
        out.scaling = "native posterior mean, ordered by ARD prior scale";
    end
    Y = embedding.transform(counts, model);
    target = {};
    residualValues = [];
    for k = 1:numel(counts)
        [mask, info] = datareader.epochMask(times{k}, events{k}, epoch);
        out.intervals{k} = info;
        if ~any(mask)
            out.status = "unavailable";
            out.reason = info.reason;
            return;
        end
        Z = inference.latent{k}(:, mask);
        out.extent(k, 1) = sqrt(mean(sum((Z-mean(Z, 2)).^2, 1)));
        out.length(k, 1) = sum(sqrt(sum(diff(Z, 1, 2).^2, 1)));
        raw = double(counts{k}(model.unitMask, mask));
        if strcmp(model.options.transform, 'sqrt')
            raw = sqrt(raw);
        end
        residual = raw-inference.prediction{k}(:, mask);
        residualValues = [residualValues; residual(:)]; %#ok<AGROW>
        target{k} = Y{k}(:, mask); %#ok<AGROW>
    end
    out.reconstructionMSE = mean(residualValues.^2);
    if strcmp(model.method, 'PCA')
        B = cat(2, target{:});
        B = B-mean(B, 2);
        total = sum(B.^2, 'all');
        captured = sum((model.loadings'*B).^2, 'all');
        singular = svd(B, 'econ');
        d = size(model.loadings, 2);
        best = sum(singular(1:min(d, numel(singular))).^2);
        if total > 0 && best > 0
            out.varianceCapture = captured/total;
            out.dimensionMatchedCapture = captured/best;
        else
            out.reason = "ZERO_TARGET_VARIANCE";
        end
    end
end
