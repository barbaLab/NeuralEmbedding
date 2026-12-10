function revision = sourceRevision(root)
% SOURCEREVISION Cached content identity; metadata detects ordinary file edits.
    if nargin < 1
        root = fileparts(fileparts(mfilename('fullpath')));
    end
    files = performance.internal.sourceFiles(root);
    paths = string(fullfile({files.folder}, {files.name}));
    stamp = performance.serializedHash({paths, [files.bytes], [files.datenum]});
    persistent lastStamp lastRevision
    if isempty(lastStamp) || ~strcmp(stamp, lastStamp)
        lastRevision = performance.serializedHash(performance.sourceManifest(root));
        lastStamp = stamp;
    end
    revision = lastRevision;
end

