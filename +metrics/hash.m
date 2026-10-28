function value = hash(data)
% HASH SHA-256 of MATLAB serialization; reproducible within the recorded release.
    bytes = getByteStreamFromArray(data);
    md = java.security.MessageDigest.getInstance('SHA-256');
    if ~isempty(bytes)
        md.update(typecast(bytes(:), 'int8'), int32(0), int32(numel(bytes)));
    end
    value = string(sprintf('%02x', typecast(md.digest(), 'uint8')));
end
