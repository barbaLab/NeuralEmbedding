function record = finalizeGPFAEvidence(outputDir, record)
% FINALIZEGPFAEVIDENCE Detect mid-run source edits and checksum saved artifacts.
    assert(strcmp(record.sourceRevision, performance.hash(performance.sourceManifest(), ...
        FieldOrder="asGiven")), ...
        'validation:SourceChanged', 'Source changed during validation; use a new output directory and rerun.');
    files = dir(fullfile(outputDir, '**', '*'));
    files = files(~[files.isdir]);
    rootRecord = fullfile(outputDir, 'run-record.json');
    files = files(~strcmp(string(fullfile({files.folder}, {files.name})), rootRecord));
    record.completedUTC = char(datetime('now', 'TimeZone', 'UTC'));
    record.artifacts = struct([]);
    for ii = 1:numel(files)
        file = fullfile(files(ii).folder, files(ii).name);
        record.artifacts(ii).file = replace(string(file(numel(outputDir)+2:end)), '\', '/');
        record.artifacts(ii).sha256 = performance.fileHash(file);
    end
    fid = fopen(fullfile(outputDir, 'run-record.json'), 'w');
    cleanup = onCleanup(@()fclose(fid));
    fprintf(fid, '%s\n', jsonencode(record, 'PrettyPrint', true));
end

