function files = sourceFiles(root)
% SOURCEFILES Maintained code and locks, excluding data and local checkouts.
%   Shared by run manifests and metric revisions. ROOT permits test fixtures.
    entries = dir(root);
    names = string({entries.name});
    packages = names([entries.isdir] & (startsWith(names, "+") | startsWith(names, "@")));
    folders = [packages, "custom", "tests", "examples", "benchmarks", "qualification", "templates", ...
        "python", "external/fast-mdlag"];
    patterns = ["*.m", "*.py", "*.c", "*.h", "*."+mexext];
    files = dir(fullfile(root, '*.m'));
    for folder = folders
        for pattern = patterns
            files = [files; dir(fullfile(root, folder, '**', pattern))]; %#ok<AGROW>
        end
    end
    locks = ["python/requirements-gpfa.txt", "python/requirements-validation.txt", "python/.python-version", ...
        "python/ne_gpfa_bridge/dependency-lock.json", ...
        "external/fast-mdlag/NE_SOURCE_LOCK.json", "external/fast-mdlag/NE_PROVENANCE.md"];
    for item = locks
        files = [files; dir(fullfile(root, item))]; %#ok<AGROW>
    end
    paths = string(fullfile({files.folder}, {files.name}));
    [~, order] = unique(paths, 'sorted');
    files = files(order);
end

