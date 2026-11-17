function revision = sourceRevision()
% SOURCEREVISION Fingerprint the maintained sources used by run manifests.
%   Includes Python/native sources and locks. File metadata invalidates the
%   in-process digest cache; the returned revision hashes file contents.
    root = fileparts(fileparts(mfilename('fullpath')));
    revision = performance.internal.sourceRevision(root);
end
