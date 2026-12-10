function h = hash(value)
% HASH SHA-256 of VALUE with struct fields in canonical (sorted) order.
%   h = performance.hash(value) orders the fields of every nested struct,
%   then hashes with performance.serializedHash. Array, table, cell and ID
%   order are preserved.
%
%   See also performance.serializedHash.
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
