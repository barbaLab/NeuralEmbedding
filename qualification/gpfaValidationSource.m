function record = gpfaValidationSource(outputDir, config)
% GPFAVALIDATIONSOURCE Bind optional validation to exact code and configuration.
%   Saves code only; private custom adapters are hashed but excluded from ZIP.
    root = fileparts(fileparts(mfilename('fullpath')));
    if ~isfolder(outputDir)
        mkdir(outputDir);
    end
    manifest = performance.sourceManifest();
    writetable(manifest, fullfile(outputDir, 'source-manifest.csv'));
    included = ~startsWith(manifest.path, 'custom/');
    zip(fullfile(outputDir, 'source-snapshot.zip'), cellstr(manifest.path(included)), root);
    [~, head] = system(sprintf('git -C "%s" rev-parse HEAD', root));
    [~, branch] = system(sprintf('git -C "%s" branch --show-current', root));
    record = struct('startedUTC', char(datetime('now', 'TimeZone', 'UTC')), ...
        'gitHead', strtrim(head), 'branch', strtrim(branch), 'dirtySnapshot', true, ...
        'sourceRevision', performance.hash(manifest, FieldOrder="asGiven"), 'manifestSha256', ...
        performance.fileHash(fullfile(outputDir, 'source-manifest.csv')), ...
        'sourceArchiveSha256', performance.fileHash(fullfile(outputDir, 'source-snapshot.zip')), ...
        'archiveOmissions', 'custom/ private overrides hashed only; unused by synthetic fixture', ...
        'matlabVersion', version, 'config', config, 'configHash', performance.hash(config));
end

