function [mask, info] = epochMask(time, events, epoch)
% EPOCHMASK Select bin centers in a half-open event-relative interval [a,b).
%   TIME and event fields use the same trial-relative seconds. Full coverage
%   is checked against bin edges. Missing events or coverage return an empty
%   mask and an explicit reason; callers must record exclusions or reject.
    time = double(time(:));
    assert(numel(time) >= 2 && all(isfinite(time)) && all(diff(time) > 0), ...
        'datareader:EpochTime', 'Supply increasing finite bin centers in seconds.');
    dt = median(diff(time));
    assert(all(abs(diff(time)-dt) < 1e-9), 'datareader:EpochTime', 'Use regular bins.');
    mask = false(size(time));
    info = struct('epoch', epoch, 'status', "unavailable", 'reason', "", ...
        'boundary', "left inclusive, right exclusive bin centers", ...
        'requestedIntervalSec', [NaN NaN], 'actualIntervalSec', [NaN NaN], ...
        'nBins', 0, 'durationSec', 0);
    if strcmp(epoch.name, 'fullTrial')
        mask(:) = true;
        interval = [time(1)-dt/2, time(end)+dt/2];
    else
        validateattributes(epoch.windowSec, {'numeric'}, {'vector', 'numel', 2, 'finite', 'increasing'});
        if ~isfield(events, epoch.referenceEvent) || ~isscalar(events.(epoch.referenceEvent)) || ...
                ~isfinite(events.(epoch.referenceEvent))
            info.reason = "MISSING_EVENT";
            return;
        end
        interval = events.(epoch.referenceEvent)+epoch.windowSec;
        if interval(1) < time(1)-dt/2-1e-9 || interval(2) > time(end)+dt/2+1e-9
            info.reason = "INCOMPLETE_WINDOW";
            return;
        end
        mask = time >= interval(1)-1e-10 & time < interval(2)-1e-10;
    end
    info.requestedIntervalSec = interval;
    if sum(mask) < 2
        mask(:) = false;
        info.reason = "TOO_FEW_BINS";
        return;
    end
    info.status = "available";
    info.actualIntervalSec = [time(find(mask, 1))-dt/2, time(find(mask, 1, 'last'))+dt/2];
    info.nBins = sum(mask);
    info.durationSec = sum(mask)*dt;
end
