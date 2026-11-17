function manifest = sourceManifest()
% SOURCEMANIFEST Hash maintained MATLAB/Python/native sources and runtime locks.
%   Returns portable relative path, SHA-256 and byte count. Includes active
%   custom overrides and runners; excludes data, deprecated code, generated
%   reports, environments and inspection checkouts. Use a new run directory
%   when the source manifest changes.
    root = fileparts(fileparts(mfilename('fullpath')));
    manifest = performance.internal.sourceManifest(root);
end
