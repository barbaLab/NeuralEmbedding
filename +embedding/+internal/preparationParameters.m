function p = preparationParameters(options)
% PREPARATIONPARAMETERS Exactly the settings that change training observations.
    fields = {'binWidthMs', 'transform', 'standardize', 'smoothWidthMs', 'minRateHz', ...
        'minActiveTrialFraction', 'unitIds'};
    p = struct();
    for f = string(fields)
        p.(f) = options.(f);
    end
end
