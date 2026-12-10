function revision = sourceRevision(root)
% SOURCEREVISION Content fingerprint of the maintained sources.
%   revision = performance.sourceRevision() hashes the source manifest of
%   this repository (performance.sourceManifest). Run manifests and metric
%   results record it. Comment and layout edits change it.
%
%   revision = performance.sourceRevision(root) fingerprints another tree
%   with the same layout (test fixtures).
%
%   File paths, sizes and modification times are a cache stamp only: when
%   they are unchanged the previous revision is returned without rehashing.
%
%   See also performance.sourceManifest.
    if nargin < 1
        root = fileparts(fileparts(mfilename('fullpath')));
    end
    files = performance.internal.sourceFiles(root);
    paths = string(fullfile({files.folder}, {files.name}));
    stamp = performance.hash({paths, [files.bytes], [files.datenum]}, FieldOrder="asGiven");
    persistent lastStamp lastRevision
    if isempty(lastStamp) || ~strcmp(stamp, lastStamp)
        lastRevision = performance.hash(performance.sourceManifest(root), FieldOrder="asGiven");
        lastStamp = stamp;
    end
    revision = lastRevision;
end
