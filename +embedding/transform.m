function Y = transform(D, model, smooth)
%TRANSFORM Apply only the preprocessing learned from training counts.
%
%   DESCRIPTION
%       Apply the affine preprocessing (unit masking, transform, centring,
%       scaling, optional Gaussian smoothing) that was learned during
%       training. Returns transformed data for new trials.
%
%   INPUTS:
%       D       — cell array of count trials (nUnits x nBins)
%       model   — fitted model struct from embedding.fit
%       smooth  — (optional) whether to apply Gaussian smoothing (default true)
%
%   OUTPUTS:
%       Y — cell array of transformed data (same size as D)
%
%   USAGE:
%       Y = transform(D, model);
%       Y = transform(D, model, false);

    if nargin < 3
        smooth = true;
    end

    Y = cell(size(D));

    for k = 1:numel(D)
        a = double(D{k}(model.unitMask, :));

        % --- Transform ---
        if strcmp(model.options.transform, 'sqrt')
            a = sqrt(a);
        end

        % --- Centre and scale ---
        a = (a - model.mean) ./ model.scale;

        % --- Optional Gaussian smoothing ---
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
