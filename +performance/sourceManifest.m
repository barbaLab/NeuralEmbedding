function manifest = sourceManifest(root)
% SOURCEMANIFEST Exact file hashes and portable paths for maintained sources.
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

