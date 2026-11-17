function requireDataHash()
% REQUIREDATAHASH Check the resolved dependency supports native SHA-256.
%   Recheck after path changes so an older installation cannot silently win.
    persistent checkedPath
    resolved = which('DataHash');
    if isempty(resolved)
        error('performance:DataHash', ...
            ['DataHash 1.9.0 or later is required. On MATLAB R2026b or later, run ' ...
             'mpminstall("datahash"); on earlier releases, install its standalone release.']);
    end
    if isequal(resolved, checkedPath)
        return;
    end
    try
        actual = DataHash(uint8([]), 'SHA-256', 'bin', 'hex', 'ForceNative', true);
        assert(strcmp(actual, ...
            'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855'));
    catch cause
        exception = MException('performance:DataHash', ...
            'DataHash at %s must support Java-free SHA-256. Install DataHash 1.9.0 or later.', ...
            resolved);
        throwAsCaller(addCause(exception, cause));
    end
    checkedPath = resolved;
end
