function info = frequencyDependency(dep)
% FREQUENCYDEPENDENCY Verify pinned native sources before use.
%   Text hashes normalize CRLF so Git checkout newline policy is immaterial.
    if nargin == 0
        root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
        dep = fullfile(root, 'external', 'fast-mdlag');
    end
    lockFile = fullfile(dep, 'NE_SOURCE_LOCK.json');
    assert(isfile(lockFile), 'embedding:Dependency', 'Missing fast-mDLAG source lock.');
    lock = jsondecode(fileread(lockFile));
    performance.internal.requireDataHash();
    for ii = 1:numel(lock.files)
        item = lock.files(ii);
        file = fullfile(dep, item.path);
        assert(isfile(file), 'embedding:Dependency', 'Missing pinned fast-mDLAG file: %s.', item.path);
        contents = strrep(fileread(file), sprintf('\r\n'), sprintf('\n'));
        bytes = unicode2native(contents, 'UTF-8');
        actual = DataHash(bytes, 'SHA-256', 'bin', 'hex');
        assert(strcmp(actual, item.sha256), 'embedding:Dependency', ...
            'fast-mDLAG source differs from the pinned snapshot: %s. Restore external/fast-mdlag.', item.path);
    end
    actualFiles = [dir(fullfile(dep, 'mDLAG', '**', '*.m')); ...
        dir(fullfile(dep, 'mDLAG', '**', '*.c')); dir(fullfile(dep, 'mDLAG', '**', '*.h'))];
    assert(numel(actualFiles) == numel(lock.files), 'embedding:Dependency', ...
        'Unexpected source files in the pinned fast-mDLAG snapshot.');
    info = struct('commit', lock.commit, 'sourceLockSha256', performance.fileHash(lockFile), ...
        'sourceVerified', true);
end

