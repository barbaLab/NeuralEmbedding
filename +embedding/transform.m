function Y = transform(D, model, smooth)
% TRANSFORM Apply a fitted model's preprocessing to count-trial cells.
%   Y = embedding.transform(D, model, smooth) retains model.unitMask,
%   applies the configured count transform, and uses the stored means and
%   scales. Output cells have retained units in rows and time bins in columns.
%
%   smooth defaults to true. When the model's smoothing width is positive,
%   the Gaussian is applied within each trial with edge normalization.
%   Y has the same cell-array shape as D; no parameters are re-estimated.

    if nargin < 3
        smooth = true;
    end

    Y = cell(size(D));

    for k = 1:numel(D)
        a = double(D{k}(model.unitMask, :));

        % Transform
        if strcmp(model.options.transform, 'sqrt')
            a = sqrt(a);
        end

        % Reuse training means and scales; test-trial statistics are not fitted.
        a = (a - model.mean) ./ model.scale;

        % Normalize edge bins by the kernel mass that overlaps this trial.
        if smooth && model.options.smoothWidthMs > 0
            sigma = model.options.smoothWidthMs / model.options.binWidthMs;
            x = -ceil(3 * sigma):ceil(3 * sigma);
            h = exp(-0.5 * (x / sigma).^2);
            h = h / sum(h);
            a = conv2(a, h, 'same') ./ conv(ones(1, size(a, 2)), h, 'same');
        end

        Y{k} = a;
    end
end
