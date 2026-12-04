function model = scientificModel(model)
% SCIENTIFICMODEL Remove volatile timing fields from a model's cache identity.
%   Fitted parameters, convergence, masks, training options and software
%   versions remain part of the identity. The original model is retained by
%   its caller; this value is used only to hash scientifically identical fits.
    if isstruct(model)
        % Quality/CV-gate timestamps and refit timings are provenance, not
        % part of the fitted model; their verdicts stay in the identity.
        volatile = intersect(fieldnames(model), {'fitTimeUTC', 'iterationSeconds', ...
            'createdUTC', 'qualityRefit'});
        if ~isempty(volatile)
            model = rmfield(model, volatile);
        end
        for j = 1:numel(model)
            for f = string(fieldnames(model))'
                model(j).(f) = metrics.internal.scientificModel(model(j).(f));
            end
        end
    elseif iscell(model)
        model = cellfun(@metrics.internal.scientificModel, model, 'UniformOutput', false);
    end
end
