function population = signature(session, area)
% signature Identify the ordered count/time population used by one area job.
%   Hashes cover binned counts and physical time, independently of display
%   masks or model parameters. They are MATLAB-release-specific identities.
    selected = string(session.area) == string(area);
    if any(strcmpi(string(area), ["All", "AllNeurons"]))
        selected(:) = true;
    end
    counts = cellfun(@(x)full(double(x(selected, :))), session.counts(:), ...
        'UniformOutput', false);
    time = session.time;
    if ~iscell(time)
        time = repmat({time}, numel(counts), 1);
    end
    time = cellfun(@(t)double(t(:)'), time(:), 'UniformOutput', false);
    population = struct('schemaVersion', 1, 'animal', string(session.animal), ...
        'session', string(session.session), 'area', string(area), ...
        'unitIds', string(session.unitIds(selected)), 'trialIds', string(session.trialIds(:)), ...
        'groupIds', string(session.groupIds(:)), 'binWidthMs', session.binWidthMs, ...
        'countsHash', performance.hash(counts), 'timeHash', performance.hash(time));
end
