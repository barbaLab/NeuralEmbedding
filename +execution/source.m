function manifest = source(cfg)
% source Hash repository code and explicitly declared external engine files.
%   Callback implementation and engineFiles join the normal source manifest.
%   Additional external dependencies must be declared in engineFiles. The
%   engines "epochs" and "taskStructure" are repository code, already hashed.
    manifest = performance.sourceManifest();
    if ~isfield(cfg, 'engine') || any(string(cfg.engine) == ["epochs", "taskStructure"])
        return;
    end
    callback = which(char(cfg.engine));
    assert(~isempty(callback) && isfile(callback), ...
        'execution:Engine', 'Cannot resolve engine %s on the MATLAB path.', cfg.engine);
    files = string(callback);
    if isfield(cfg, 'engineFiles')
        files = [files; string(cfg.engineFiles(:))];
    end
    root = fileparts(fileparts(mfilename('fullpath')));
    for filename = unique(files, 'stable')'
        assert(isfile(filename), 'execution:EngineSource', 'Missing engine dependency: %s.', filename);
        [ok, info] = fileattrib(char(filename));
        assert(ok, 'execution:EngineSource', 'Cannot resolve source path: %s.', filename);
        filename = string(info.Name);
        if startsWith(filename, string(root)+filesep)
            continue;
        end
        file = dir(filename);
        row = table("external:"+filename, string(performance.fileHash(filename)), file.bytes, ...
            'VariableNames', {'path', 'sha256', 'bytes'});
        manifest = [manifest; row]; %#ok<AGROW>
    end
end
