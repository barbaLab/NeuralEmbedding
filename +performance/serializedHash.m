function value = serializedHash(data)
% SERIALIZEDHASH SHA-256 of MATLAB serialization; reproducible within the recorded release.
    bytes = getByteStreamFromArray(data);
    performance.internal.requireDataHash();
    % Preserve the serialized bytes used by existing cache and artifact keys.
    value = string(DataHash(bytes, 'SHA-256', 'bin', 'hex'));
end
