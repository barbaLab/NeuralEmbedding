function manifest = sourceManifest(root)
% SOURCEMANIFEST SHA-256 and portable path of every maintained source file.
%   manifest = performance.sourceManifest() returns a table (path, sha256,
%   bytes), sorted by path, for the MATLAB, Python and native sources and
%   runtime locks of this repository (performance.internal.sourceFiles).
%   Data, deprecated code, generated reports and environments are excluded.
%   Use a new run directory when the manifest changes.
%
%   manifest = performance.sourceManifest(root) lists another tree with the
%   same layout (test fixtures).
%
%   See also performance.sourceRevision, performance.fileHash.
    if nargin < 1
        root = fileparts(fileparts(mfilename('fullpath')));
    end
    files = performance.internal.sourceFiles(root);
    paths = strings(numel(files), 1);
    hashes = paths;
    bytes = zeros(numel(files), 1);
    for ii = 1:numel(files)
        file = fullfile(files(ii).folder, files(ii).name);
        paths(ii) = replace(string(file(numel(root)+2:end)), '\', '/');
        hashes(ii) = performance.fileHash(file);
        bytes(ii) = files(ii).bytes;
    end
    manifest = table(paths, hashes, bytes, 'VariableNames', {'path', 'sha256', 'bytes'});
    manifest = sortrows(manifest, 'path');
end
