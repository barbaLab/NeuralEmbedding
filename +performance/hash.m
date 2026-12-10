function h = hash(value)
% HASH Canonical struct field ordering, preserving array, table and ID order.
    h = performance.serializedHash(canonical(value));
end
function x = canonical(x)
    if isstruct(x)
        x = orderfields(x);
        for j = 1:numel(x)
            for f = string(fieldnames(x))'
                x(j).(f) = canonical(x(j).(f));
            end
        end
    elseif iscell(x)
        x = cellfun(@canonical, x, 'UniformOutput', false);
    end
end
