function tests = testEventDensity
% testEventDensity Check event density along normalized trial arclength.
%   computeEventDensity computes each trial's cumulative arclength with a
%   local function ported from deprecated/+metrics/+compute/arclength.m.
%   The reference here recomputes the density with that original file.
    tests = functiontests(localfunctions);
end

function ne = fixture(dimension)
    % Twelve trials of six units by 24 bins at 50 Hz, fitted with PCA of the
    % given dimension (default 3).
    if nargin < 1
        dimension = 3;
    end
    stream = RandStream('mt19937ar', 'Seed', 20261202);
    D = cell(12, 1);
    for ii = 1:numel(D)
        D{ii} = randi(stream, [0 5], 6, 24);
    end
    data = datareader.read(D, struct('fs', 50, 'animal', "animal", ...
        'session', "session", 'unitIds', "unit" + string((1:6)'), ...
        'trialIds', "trial" + string((1:12)')));
    ne = NeuralEmbedding(data, 'fitOptions', struct('dimension', dimension));
    ne.findEmbedding('PCA');

    % Two labels at interior sample times, with one event per trial each.
    evts = struct('Ts', {}, 'Name', {}, 'Trial', {});
    for tt = 1:ne.nTrial
        time = ne.TrialTime{tt};
        if tt <= 9
            ts = time(randi(stream, [2 numel(time)-1]));
            evts(end+1) = struct('Ts', ts, 'Name', "reach", 'Trial', tt); %#ok<AGROW>
        end
        if tt >= 4
            ts = time(randi(stream, [2 numel(time)-1]));
            evts(end+1) = struct('Ts', ts, 'Name', "grasp", 'Trial', tt); %#ok<AGROW>
        end
    end
    ne.addEvents(evts);
end

function testMatchesDeprecatedArclength(t)
    ne = fixture();
    labels = ["grasp" "reach"];
    nbins = 20;
    npoints = 40;
    [f, xi, evtLbl] = ne.computeEventDensity(labels, nbins, npoints);

    % Append the archive so live functions keep precedence while the original
    % metrics.compute.arclength becomes available for the reference only.
    root = fileparts(fileparts(mfilename('fullpath')));
    t.applyFixture(matlab.unittest.fixtures.PathFixture( ...
        fullfile(root, 'deprecated'), 'Position', 'end'));
    [fRef, xiRef] = referenceDensity(ne, labels, nbins, npoints);

    t.verifyEqual(evtLbl, labels);
    t.verifyEqual(f, fRef);
    t.verifyEqual(xi, xiRef);
    % Guard against an empty comparison: both labels have a density.
    t.verifyTrue(all(isfinite(f), 'all'));
end

function testOneDimensionKeepsOriginalError(t)
    % The original arclength needed at least two coordinates; so does the port.
    ne = fixture(1);
    t.verifyError(@()ne.computeEventDensity("reach"), ...
        'ARCLENGTH:insufficientarguments');
end

function testEndToEndOutputs(t)
    ne = fixture();
    [f, xi, evtLbl] = ne.computeEventDensity();
    t.verifyEqual(evtLbl, ["grasp" "reach"]);
    t.verifySize(f, [2 50]);
    t.verifySize(xi, [2 50]);
    t.verifyTrue(all(isfinite(f), 'all') && all(isfinite(xi), 'all'));
    t.verifyTrue(all(f >= 0, 'all'));

    % A label without events returns NaN rows and warns.
    [~, fMissing, xiMissing] = evalc('ne.computeEventDensity("absent", 20, 10)');
    t.verifyTrue(all(isnan(fMissing), 'all') && all(isnan(xiMissing), 'all'));
    t.verifySize(fMissing, [1 10]);

    % An object array returns one cell per object.
    [fArray, ~, lblArray] = computeEventDensity([ne; ne], "reach", 20, 10);
    t.verifyClass(fArray, 'cell');
    t.verifySize(fArray, [1 2]);
    t.verifyEqual(fArray{1}, fArray{2});
    t.verifyEqual(lblArray{1}, "reach");
end

function [f, xi] = referenceDensity(ne, labels, nbins, npoints)
    % Recompute computeEventDensity label by label with the original
    % arclength file, without the method's shared per-trial pass.
    edges = linspace(0, 1, nbins + 1);
    midPoints = [edges(1:end-1) + diff(edges) ./ 2, nan];
    names = string({ne.Events.Name});
    trials = [ne.Events.Trial];
    ts = [ne.Events.Ts];
    f = nan(numel(labels), npoints);
    xi = nan(numel(labels), npoints);
    for ee = 1:numel(labels)
        positions = [];
        occupancy = [];
        for tt = 1:ne.nTrial
            isEvent = names == labels(ee) & trials == tt;
            if ~any(isEvent)
                continue
            end
            rows = num2cell(ne.E{tt}, 2);
            [~, ~, cumarc] = metrics.compute.arclength(rows{:});
            cumarc = cumarc ./ max(cumarc);
            [counts, ~, binIdx] = histcounts([0; cumarc], edges);
            counts = [counts nan]; %#ok<AGROW> % index nbins+1 marks out-of-range
            time = ne.TrialTime{tt}(:);
            eventTs = ts(isEvent);
            eventTs = eventTs(eventTs > time(1) & eventTs < time(end));
            nearest = round(interp1(time, 1:numel(time), eventTs, "nearest"));
            nearest = max(1, min(numel(binIdx), nearest));
            bins = binIdx(nearest);
            bins(bins == 0) = nbins + 1;
            positions = [positions, midPoints(bins)]; %#ok<AGROW>
            occupancy = [occupancy, counts(bins)]; %#ok<AGROW>
        end
        keep = ~isnan(positions) & ~isnan(occupancy) & occupancy > 0;
        [f(ee, :), xi(ee, :)] = ksdensity(positions(keep), ...
            Weights = 1 ./ occupancy(keep), NumPoints = npoints, ...
            Bandwidth = "normal-approx", Support = [0-eps 1+eps], ...
            BoundaryCorrection = "reflection");
    end
end
