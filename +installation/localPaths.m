function folders = localPaths(root)
% LOCALPATHS Only dependency entry folders, never recursive package subfolders.
    dependencies = installation.manifest();
    folders = strings(0, 1);
    for ii = 1:height(dependencies.fileExchange)
        item = dependencies.fileExchange(ii, :);
        folder = fullfile(root, '.neuralembedding', 'matlab', item.Name, item.Subfolder);
        if isfolder(folder)
            folders(end+1, 1) = folder; %#ok<AGROW>
        end
    end
end
