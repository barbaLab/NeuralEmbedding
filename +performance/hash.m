function h = hash(value, opts)
% HASH SHA-256 of the MATLAB serialization of VALUE.
%   h = performance.hash(value) orders the fields of every struct, including
%   structs nested in structs and cells, then hashes the bytes of
%   getByteStreamFromArray. Two structs with the same fields in a different
%   order hash equally. Array, table, cell and ID order are preserved; class
%   and shape change the value.
%
%   h = performance.hash(value, FieldOrder="asGiven") hashes the
%   serialization as given, without ordering fields. The metric results,
%   split registries and epoch/task-structure records store hashes made this
%   way, so those call sites keep it until they are revalidated.
%
%   The two field orders give different values for the same struct and are
%   not interchangeable. Values are reproducible within one recorded
%   release. To hash the bytes of a file, use performance.fileHash.
%
%   See also performance.fileHash.
    arguments
        value
        opts.FieldOrder (1,1) string {mustBeMember(opts.FieldOrder, ["sorted", "asGiven"])} = "sorted"
    end
    if opts.FieldOrder == "sorted"
        value = canonical(value);
    end
    bytes = getByteStreamFromArray(value);
    performance.internal.requireDataHash();
    % Preserve the serialized bytes used by existing cache and artifact keys.
    h = string(DataHash(bytes, 'SHA-256', 'bin', 'hex'));
end

function x = canonical(x)
% canonical Sort struct fields recursively, through structs and cells.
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
