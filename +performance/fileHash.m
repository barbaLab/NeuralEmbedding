function h = fileHash(path)
% FILEHASH Stream file bytes without materializing large MAT artifacts in RAM.
    f = fopen(path, 'rb');
    assert(f >= 0, 'performance:File', 'Cannot read %s.', path);
    c = onCleanup(@()fclose(f));  %#ok<NASGU>
    md = java.security.MessageDigest.getInstance('SHA-256');
    while ~feof(f)
        bytes = fread(f, 1024*1024, '*uint8');
        if ~isempty(bytes)
            md.update(typecast(bytes, 'int8'), int32(0), int32(numel(bytes)));
        end
    end
    h = string(sprintf('%02x', typecast(md.digest(), 'uint8')));
end
