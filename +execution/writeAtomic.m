function hash = writeAtomic(path, value, replace)
% WRITEATOMIC Publish a complete MAT payload or JSON sidecar in one directory.
%   hash = execution.writeAtomic(path,value,replace) writes a unique temporary
%   file in PATH's parent, hashes its bytes, then renames it to PATH. MAT VALUE
%   is a scalar struct whose fields become saved variables. JSON VALUE is
%   encoded with explicit formatting. REPLACE defaults to false.
%
%   Completed scientific records are immutable. Replacement is reserved for
%   coordinator progress/summary files. Completion markers must be written
%   AFTER their data record and digest; a partial write is never complete.
%   The guarantee assumes rename semantics on the chosen local filesystem.
%
%   See also execution.readJob, performance.fileHash.
    if nargin < 3
        replace = false;
    end
    scope = performance.recordStage('serialization: atomic artifact');  %#ok<NASGU>
    assert(replace || ~isfile(path), 'execution:LockedArtifact', 'Artifact already exists: %s', path);
    [folder, ~, ext] = fileparts(path);
    if ~isfolder(folder)
        mkdir(folder);
    end
    temp = strcat(tempname(folder),ext); cleanup = onCleanup(@()removeTemporary(temp));  %#ok<NASGU>
    if strcmpi(ext, '.mat')
        save(temp, '-struct', 'value', '-v7.3');
    elseif strcmpi(ext, '.json')
        f = fopen(temp, 'w');
        assert(f >= 0, 'execution:Write', 'Cannot write temporary artifact.');
        closer = onCleanup(@()fclose(f));
        fprintf(f, '%s', jsonencode(value, 'PrettyPrint', true));
        clear closer;
    else
        error('execution:Format', 'Atomic storage accepts MAT or JSON.');
    end
    hash = performance.fileHash(temp);
    if replace
        [ok, message] = movefile(temp, path, 'f');
    else
        [ok, message] = movefile(temp, path);
    end
    assert(ok, 'execution:Write', '%s', message);
end
function removeTemporary(path)
    if isfile(path)
        delete(path);
    end
end
