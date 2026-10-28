function [sessions, cfg] = syntheticFixture(nSessions)
% SYNTHETICFIXTURE Deterministic, grouped, two-area fixture for scheduler scaling.
    if nargin < 1
        nSessions = 4;
    end
    stream = RandStream('Threefry', 'Seed', 219);
    D = cell(8, 1);
    for k = 1:8
        D{k} = randi(stream, 5, 8, 24);
    end
    s = struct('animal', "synthetic", 'session', "session1", 'phase', "Pre", 'counts', {D}, ...
        'time', (0:23)*.02, 'binWidthMs', 20, 'unitIds', "u"+string((1:8)'), ...
        'area', repelem(["A";"B"], 4), 'trialIds', (1:8)', 'groupIds', repelem((1:4)', 2));
    sessions = repmat(s, nSessions, 1);
    for j = 1:nSessions
        sessions(j).session = "session"+j;
    end
    cfg = struct('seed', 7, 'areas', ["A", "B"], 'methods', "PCA", 'dimensions', [1 2], ...
        'outerFolds', 2, 'innerFolds', 2, 'foldMode', 'blocked', 'binWidthMs', 20, ...
        'fitOptions', embedding.options(), 'nShuffle', 9, 'null', 'circularShift', 'useParallel', false);
end
