function sessions = r03FromTank(tank, unitMap, cfg)
%R03FROMTANK Explicit sorted-unit adapter, no inferred channel-as-unit identity.
% unitMap columns: animal, session, unitId, channel, cluster, area.
% cfg.sessionInfo: animal, session, phase, recordingStartSec, recordingEndSec.
required={'animal','session','unitId','channel','cluster','area'};
assert(istable(unitMap) && all(ismember(required,unitMap.Properties.VariableNames)), ...
    'embedding:UnitMap','Supply the validated sorted-unit mapping table.');
info=cfg.sessionInfo;
assert(istable(info) && all(ismember({'animal','session','phase','recordingStartSec','recordingEndSec'},info.Properties.VariableNames)), ...
    'embedding:SessionInfo','Supply acquisition bounds and Pre/Post phase in cfg.sessionInfo.');
sessions=struct([]);
for aa=1:numel(tank.Children)
    animal=string(tank.Children(aa).Name);
    if ~isempty(cfg.animals) && ~ismember(animal,cfg.animals), continue; end
    blocks=tank{aa,:};
    for b=1:numel(blocks)
        block=blocks(b); session=string(block.Meta.ExpPhase);
        eligible=find(string(info.animal)==animal & string(info.session)==session);
        if isempty(eligible), continue; end
        assert(isscalar(eligible),'embedding:SessionInfo','Session metadata keys must be unique.');
        meta=info(eligible,:);
        assert(isfinite(meta.recordingStartSec) && isfinite(meta.recordingEndSec) && ...
            meta.recordingEndSec>meta.recordingStartSec,'embedding:Bounds','Invalid acquisition bounds.');
        map=unitMap(string(unitMap.animal)==animal & string(unitMap.session)==session,:);
        assert(~isempty(map),'embedding:UnitMap','No sorted-unit mapping for %s/%s.',animal,session);
        assert(numel(unique(string(map.unitId)))==height(map),'embedding:UnitMap','Duplicate matched unit IDs.');
        assert(height(unique(map(:,{'channel','cluster'})))==height(map),'embedding:UnitMap','A sorted cluster cannot appear twice.');
        validateattributes(map.cluster,{'numeric'},{'integer','positive','finite'});
        validateattributes(map.channel,{'numeric'},{'integer','positive','finite'});
        events=block.filterEvt({'Name','Stereotyped','Data',1},{'Name',cfg.alignmentEvent});
        assert(~isempty(events),'embedding:Trials','No alignment events for %s/%s.',animal,session);
        ids=[events.Trial]; [~,~,g]=unique(ids); counts=accumarray(g(:),1);
        single=counts(g)==1; events=events(single);
        times=[events.Ts]; trialIds=[events.Trial];
        valid=times+cfg.window(1)>=meta.recordingStartSec & times+cfg.window(2)<=meta.recordingEndSec;
        excluded=trialIds(~valid); times=times(valid); trialIds=trialIds(valid);
        assert(~isempty(times),'embedding:Trials','No eligible trials for %s/%s.',animal,session);
        [times,order]=sort(times); trialIds=trialIds(order);
        spikes=cell(height(map),1);
        for u=1:height(map), spikes{u}=block.getSpikeTimes(map.channel(u),map.cluster(u)); end
        [D,time]=embedding.binSpikes(spikes,times,cfg.window,cfg.binWidthMs);
        % Connected overlapping windows are a single CV group.
        groups=cumsum([true,diff(times)>=diff(cfg.window)]);
        s=struct('animal',animal,'session',session,'phase',string(meta.phase), ...
            'counts',{D},'time',time,'binWidthMs',cfg.binWidthMs,'unitIds',string(map.unitId(:)), ...
            'area',string(map.area(:)),'trialIds',trialIds(:),'alignmentTimes',times(:), ...
            'groupIds',groups(:),'excludedBoundaryTrials',excluded(:), ...
            'duplicateEventTrials',ids(counts(g)>1),'unitMap',map);
        sessions=[sessions;s]; %#ok<AGROW>
    end
end
assert(~isempty(sessions),'embedding:Sessions','No sessions selected.');
end
