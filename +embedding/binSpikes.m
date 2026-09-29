function [D,time] = binSpikes(spikes, alignmentTimes, window, binWidthMs)
%BINSPIKES Keep one row per supplied unit, including units with no spikes.
validateattributes(alignmentTimes,{'numeric'},{'vector','real','finite','nonempty'});
validateattributes(window,{'numeric'},{'vector','numel',2,'real','finite'});
validateattributes(binWidthMs,{'numeric'},{'scalar','finite','positive'});
step=binWidthMs/1000; nb=diff(window)/step;
assert(nb>=2 && abs(nb-round(nb))<1e-8,'embedding:Window','Window must contain an integer number of bins.');
edges=window(1)+(0:round(nb))*step; time=edges(1:end-1)+step/2;
D=cell(numel(alignmentTimes),1);
for t=1:numel(D)
    D{t}=zeros(numel(spikes),numel(time));
    for u=1:numel(spikes)
        ts=double(spikes{u}(:));
        assert(all(isfinite(ts)),'embedding:Spikes','Spike timestamps must be finite.');
        rel=ts-alignmentTimes(t); rel=rel(rel>=window(1) & rel<window(2));
        D{t}(u,:)=histcounts(rel,edges);
    end
end
end
