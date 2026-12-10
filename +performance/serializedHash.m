function value = serializedHash(data)
% SERIALIZEDHASH SHA-256 of the MATLAB serialization of DATA, as given.
%   value = performance.serializedHash(data) hashes the bytes of
%   getByteStreamFromArray(data). Field order, class, shape and element order
%   all change the value, so it is reproducible within one recorded release.
%   Cache keys, split hashes and stored artifact hashes use it.
%
%   performance.hash orders struct fields first; use it when two structs with
%   the same fields in a different order must hash equally. The two give
%   different values for the same struct and are not interchangeable.
%
%   See also performance.hash, performance.fileHash.
    bytes = getByteStreamFromArray(data);
    performance.internal.requireDataHash();
    % Preserve the serialized bytes used by existing cache and artifact keys.
    value = string(DataHash(bytes, 'SHA-256', 'bin', 'hex'));
end
