function revision=sourceRevision()
%SOURCEREVISION Content fingerprint for metric and fitted-backend source.
root=fileparts(fileparts(mfilename('fullpath'))); folders={'+metrics','+embedding','+diagnostics','+datareader','@NeuralEmbedding'};
files=struct([]);
for j=1:numel(folders), files=[files;dir(fullfile(root,folders{j},'**','*.m'))]; end %#ok<AGROW>
paths=string(fullfile({files.folder},{files.name})); [paths,order]=sort(paths); files=files(order);
stamp=metrics.hash({paths,[files.bytes],[files.datenum]});
persistent lastStamp lastRevision
if isempty(lastStamp) || ~strcmp(stamp,lastStamp)
    contents=cellfun(@fileread,cellstr(paths),'UniformOutput',false);
    lastRevision=metrics.hash({erase(paths,string(root)),contents}); lastStamp=stamp;
end
revision=lastRevision;
end
