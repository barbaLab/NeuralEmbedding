function p = predictionOptions(method, options)
% PREDICTIONOPTIONS Choose a method-specific backend from an explicit opt-in.
    options = performance.backends(options);
    p = struct('Backend', 'reference');
    if strcmp(options.Prediction, 'optimized')
        if strcmpi(method, 'FA')
            p.Backend = 'faPrecision';
        elseif strcmpi(method, 'GPFA')
            p.Backend = 'gpfaMeanOnly';
        end
    end
end
