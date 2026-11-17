function revision = sourceRevision(root)
% SOURCEREVISION Cached content identity; metadata detects ordinary file edits.
    files = performance.internal.sourceFiles(root);
    paths = string(fullfile({files.folder}, {files.name}));
    stamp = metrics.hash({paths, [files.bytes], [files.datenum]});
    persistent lastStamp lastRevision
    if isempty(lastStamp) || ~strcmp(stamp, lastStamp)
        lastRevision = metrics.hash(performance.internal.sourceManifest(root));
        lastStamp = stamp;
    end
    revision = lastRevision;
end

