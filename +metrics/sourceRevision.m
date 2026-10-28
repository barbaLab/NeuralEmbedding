function revision = sourceRevision()
% SOURCEREVISION Fingerprint active metric, fitting, execution and override code.
%   Volatile file metadata only invalidates the in-process digest cache. The
%   returned revision hashes relative source paths and contents, including
%   active private custom overrides when present; deprecated code is excluded.
    root = fileparts(fileparts(mfilename('fullpath')));
    folders = {'+metrics', '+embedding', '+diagnostics', '+datareader', '@NeuralEmbedding', ...
        '+performance', '+execution', 'custom'};
    files = struct([]);
    for j = 1:numel(folders)
        files = [files;dir(fullfile(root, folders{j}, '**', '*.m')); ...
            dir(fullfile(root, folders{j}, '**', ['*.' mexext]))];  %#ok<AGROW>
    end
    paths = string(fullfile({files.folder}, {files.name}));
    [paths, order] = sort(paths);
    files = files(order);
    stamp = metrics.hash({paths, [files.bytes], [files.datenum]});
    persistent lastStamp lastRevision
    if isempty(lastStamp) || ~strcmp(stamp, lastStamp)
        contents = cell(numel(paths), 1);
        for j = 1:numel(paths)
            if endsWith(paths(j), '.m')
                contents{j} = fileread(paths(j));
            else
                contents{j} = performance.fileHash(paths(j));
            end
        end
        lastRevision = metrics.hash({erase(paths, string(root)), contents});
        lastStamp = stamp;
    end
    revision = lastRevision;
end
