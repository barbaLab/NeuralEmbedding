function manifest = sourceManifest()
%SOURCEMANIFEST Hash analysis source and vendored runtime binaries per run.
root=fileparts(fileparts(mfilename('fullpath')));
files=[dir(fullfile(root,'**','*.m'));dir(fullfile(root,'**',['*.' mexext]))];
path=strings(numel(files),1); sha256=path; bytes=zeros(numel(files),1);
for j=1:numel(files)
    name=fullfile(files(j).folder,files(j).name);
    f=fopen(name,'rb'); assert(f>=0,'embedding:Source','Cannot read %s.',name);
    cleanup=onCleanup(@()fclose(f)); data=fread(f,Inf,'*uint8'); clear cleanup;
    md=java.security.MessageDigest.getInstance('SHA-256');
    if ~isempty(data), md.update(typecast(data,'int8'),int32(0),int32(numel(data))); end
    sha256(j)=string(sprintf('%02x',typecast(md.digest(),'uint8')));
    path(j)=string(name(numel(root)+2:end)); bytes(j)=numel(data);
end
manifest=table(path,sha256,bytes);
end
