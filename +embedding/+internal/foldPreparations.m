function prepared = foldPreparations(D, method, p, fold, groups, maxBytes)
% FOLDPREPARATIONS Bounded per-call caches, built only from each training split.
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
