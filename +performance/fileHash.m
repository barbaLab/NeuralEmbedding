function h = fileHash(path)
% FILEHASH SHA-256 of file bytes using Java-free DataHash (1.9.0 or later).
%   DataHash streams files without materializing large MAT artifacts in RAM.
    f = fopen(path, 'rb');
    assert(f >= 0, 'performance:File', 'Cannot read %s.', path);
    fclose(f);
    performance.internal.requireDataHash();
    h = string(DataHash(path, 'SHA-256', 'file', 'hex'));
end
