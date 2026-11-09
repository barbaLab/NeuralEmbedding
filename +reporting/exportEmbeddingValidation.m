function manifest = exportEmbeddingValidation(report, figures, folder, varargin)
% EXPORTEMBEDDINGVALIDATION Archive frozen validation tables and gramm figures.
%   MANIFEST = reporting.exportEmbeddingValidation(REPORT, FIGURES, FOLDER)
%   creates a new or empty destination, saves the source tables and MAT
%   report, and exports graphics. No fitting, inference or scoring occurs.
    p = inputParser;
    p.addParameter('Formats', ["pdf", "png", "svg"]);
    p.parse(varargin{:});
    formats = lower(string(p.Results.Formats));
    assert(all(ismember(formats, ["pdf", "png", "svg"])), ...
        'reporting:Format', 'Choose PDF, PNG and/or SVG.');
    folder = char(string(folder));
    if isfolder(folder)
        existing = dir(folder);
        assert(numel(existing) == 2, 'reporting:ExistingOutputs', ...
            'The destination must be new or empty; existing outputs are never overwritten.');
    else
        [ok, message] = mkdir(folder);
        assert(ok, 'reporting:Folder', '%s', message);
    end
    assert(isstruct(report) && isfield(report, 'metadata'), ...
        'reporting:Schema', 'Pass a normalized report.');
    manifest = struct('schemaVersion', 1, 'generatedUTC', ...
        string(datetime('now', 'TimeZone', 'UTC')), ...
        'software', "NeuralEmbedding validation reporting", ...
        'grammPath', string(which('gramm')), 'scientificallyValidated', false, ...
        'files', strings(0, 1), 'warnings', strings(0, 1));
    save(fullfile(folder, 'report.mat'), 'report', '-v7.3');
    manifest.files(end+1) = "report.mat";
    names = {'outerFolds', 'innerCandidates', 'finalFits', ...
        'sessionSummaries', 'groupSummaries', 'integrity'};
    for ii = 1:numel(names)
        name = names{ii};
        tab = report.(name);
        if istable(tab) && width(tab) > 0
            filename = name + ".csv";
            writetable(tab, fullfile(folder, filename));
            manifest.files(end+1) = filename;
        else
            manifest.warnings(end+1) = "Table unavailable: " + name;
        end
    end
    if nargin >= 2 && ~isempty(figures)
        keys = fieldnames(figures);
        for ii = 1:numel(keys)
            key = keys{ii};
            item = figures.(key);
            if isfield(item, 'note') && contains(string(item.note), "No valid input")
                manifest.warnings(end+1) = "Panel unavailable: " + string(key);
            end
            if istable(item.source) && width(item.source) > 0
                filename = "figure_" + string(key) + "_source.csv";
                writetable(item.source, fullfile(folder, filename));
                manifest.files(end+1) = filename;
            end
            if ~isgraphics(item.handle)
                manifest.warnings(end+1) = "Figure handle not valid: " + string(key);
                continue;
            end
            for fmt = formats
                filename = string(key) + "." + fmt;
                output = fullfile(folder, filename);
                try
                    switch fmt
                        case 'svg'
                            print(item.handle, output, '-dsvg');
                        case 'pdf'
                            exportgraphics(item.handle, output, 'ContentType', 'vector');
                        case 'png'
                            exportgraphics(item.handle, output, 'Resolution', 180);
                    end
                    manifest.files(end+1) = filename;
                catch ex
                    manifest.warnings(end+1) = "Unable to export " + filename + ": " + string(ex.message);
                end
            end
        end
    end
    metadata = report.metadata;
    fid = fopen(fullfile(folder, 'metadata.json'), 'w');
    assert(fid > 0, 'reporting:File', 'Unable to create metadata.json.');
    cleanup = onCleanup(@()fclose(fid)); %#ok<NASGU>
    fprintf(fid, '%s\n', jsonencode(metadata));
    manifest.files(end+1) = "metadata.json";
    clear cleanup;
    fid = fopen(fullfile(folder, 'manifest.json'), 'w');
    assert(fid > 0, 'reporting:File', 'Unable to create manifest.json.');
    cleanup = onCleanup(@()fclose(fid)); %#ok<NASGU>
    fprintf(fid, '%s\n', jsonencode(manifest));
end
