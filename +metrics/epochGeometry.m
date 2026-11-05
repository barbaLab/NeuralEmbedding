function out = epochGeometry(model, inference, counts, time, events, epoch, T, population, trainIds)
% EPOCHGEOMETRY Reuse registered trajectory metrics on explicit epoch slices.
%   Outcomes are evaluated separately. Event-relative grids that differ
%   across trials are reported unsupported by dispersion, never interpolated.
    selected = inference;
    relativeTime = time;
    for k = 1:numel(counts)
        [mask, info] = datareader.epochMask(time{k}, events{k}, epoch);
        if ~any(mask)
            out = struct('status', "unavailable", 'reason', info.reason);
            return;
        end
        selected.latent{k} = inference.latent{k}(:, mask);
        counts{k} = counts{k}(:, mask);
        relativeTime{k} = time{k}(mask);
        if ~strcmp(epoch.name, 'fullTrial')
            relativeTime{k} = relativeTime{k}-events{k}.(epoch.referenceEvent);
        end
    end
    meta = struct('AnimalID', T.animal_id, 'SessionID', T.session_id, 'Phase', T.phase, ...
        'Area', population, 'ConditionID', T.trial_outcome, 'TrialID', T.sample_id, ...
        'OriginalTrialID', T.original_trial_id, 'GroupID', T.trial_group_id, ...
        'fitTrialIDs', trainIds);
    in = metrics.fromEmbedding(model, selected, counts, relativeTime, meta);
    out = struct('epoch', epoch, 'records', {{}});
    for condition = unique(T.trial_outcome)'
        for name = ["trajectoryLength", "trajectoryDispersion"]
            for normalization = ["none", "sessionRadius"]
                q = metrics.evaluate(in, name, struct('ConditionID', condition, 'Normalize', normalization));
                out.records{end+1, 1} = q;
            end
        end
    end
end
