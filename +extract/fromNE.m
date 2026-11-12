function sessions = fromNE(NE, p)
% fromNE Extract unsmoothed count sessions from NeuralEmbedding objects.
%   sessions = extract.fromNE(NE, options) accepts a scalar, an object array
%   of any shape, or a cell array of scalar objects. Array order is retained.
%   It reads D and RawTime, ignoring display masks, cached fits and smoothing.
%   The input handles are never changed or included in the returned structs.
%
%   Options: binWidthMs ([] preserves raw sampling), window ([] keeps the
%   complete trials), animals ([] keeps all), conditions ([] keeps all).
%   window is [start, end) in seconds on the stored raw sample timestamps.
%   Consecutive raw counts are summed; times are the mean sample timestamps.
%   Complete trials may differ in length. Trailing incomplete bins are
%   discarded and counted; an explicit window must contain whole bins.
%
%   Stored unit/trial/group IDs retain their order. Missing IDs become
%   labelled row identifiers, without establishing chronology, longitudinal
%   unit matching or acquisition independence. Phase comes only from Meta.Phase.
%
%   See also validateNE, execution.config, extract.signature.
    if nargin < 2
        p = struct();
    end
    defaults = struct('binWidthMs', [], 'window', [], ...
        'animals', strings(0, 1), 'conditions', strings(0, 1));
    assert(isstruct(p) && isscalar(p) && ...
        isempty(setdiff(fieldnames(p), fieldnames(defaults))), ...
        'extract:Options', 'Use binWidthMs, window, animals and conditions.');
    for field = string(fieldnames(defaults))'
        if ~isfield(p, field)
            p.(field) = defaults.(field);
        end
    end
    if ~isempty(p.binWidthMs)
        validateattributes(p.binWidthMs, {'numeric'}, {'real', 'finite', 'scalar', 'positive'});
    end
    if ~isempty(p.window)
        validateattributes(p.window, {'numeric'}, {'real', 'finite', 'vector', 'numel', 2});
        assert(p.window(2) > p.window(1), 'extract:Window', 'Window end must follow its start.');
    end
    if iscell(NE)
        assert(~isempty(NE) && all(cellfun(@(x)isa(x, 'NeuralEmbedding') && isscalar(x), NE(:))), ...
            'extract:Input', 'Each cell must contain one NeuralEmbedding object.');
        NE = [NE{:}];
    end
    assert(isa(NE, 'NeuralEmbedding') && ~isempty(NE), ...
        'extract:Input', 'Supply a nonempty NeuralEmbedding array.');

    records = cell(numel(NE), 1);
    for ii = 1:numel(NE)
        ne = NE(ii);
        if ~isempty(p.animals) && ~ismember(string(ne.Animal), string(p.animals))
            continue;
        end
        D = datareader.trials(ne.D);
        times = ne.RawTime;
        assert(iscell(times) && numel(times) == numel(D), ...
            'extract:Time', 'RawTime must contain one time vector per raw trial.');
        nUnits = size(D{1}, 1);
        nTrials = numel(D);
        [unitIds, unitSource] = identifiers(ne.UnitIds, nUnits, true, "unitRow");
        [trialIds, trialSource] = identifiers(ne.TrialIds, nTrials, true, "trialRow");
        [groupIds, groupSource] = identifiers(ne.GroupIds, nTrials, false, "groupRow");
        area = labels(ne.Area, nUnits, "unspecified");
        conditions = labels(ne.Conditions, nTrials, "unspecified");
        animal = string(ne.Animal);
        session = string(ne.Session);
        assert(isscalar(animal) && isscalar(session) && ...
            ~ismissing(animal) && ~ismissing(session), ...
            'extract:Session', 'Animal and Session must be scalar text.');

        B = cell(nTrials, 1);
        time = cell(nTrials, 1);
        rawSamples = zeros(nTrials, 2);
        discarded = zeros(nTrials, 1);
        dt = NaN;
        binWidthMs = p.binWidthMs;
        for tt = 1:nTrials
            t = double(times{tt}(:)');
            assert(numel(t) >= 2 && numel(t) == size(D{tt}, 2) && all(isfinite(t)), ...
                'extract:Time', 'Each raw time grid must match its trial and have at least two samples.');
            stepSec = t(2)-t(1);
            assert(stepSec > 0 && all(abs(diff(t)-stepSec) <= max(1e-12, stepSec*1e-8)), ...
                'extract:Time', 'Raw sample times must increase at one uniform spacing.');
            if tt == 1
                dt = stepSec;
                if isempty(binWidthMs)
                    binWidthMs = 1000*dt;
                end
            end
            assert(abs(stepSec-dt) <= max(1e-12, dt*1e-8), ...
                'extract:Time', 'Raw sampling intervals must agree across trials.');
            ratio = binWidthMs/(1000*dt);
            assert(ratio >= 1-1e-8 && abs(ratio-round(ratio)) < 1e-6, ...
                'extract:BinWidth', 'binWidthMs must be an integer multiple of raw sampling.');
            step = round(ratio);
            ix = 1:numel(t);
            if ~isempty(p.window)
                tol = dt*1e-6;
                ix = find(t >= p.window(1)-tol & t < p.window(2)-tol);
                expected = diff(p.window)/dt;
                assert(abs(expected-round(expected)) < 1e-6 && numel(ix) == round(expected), ...
                    'extract:Window', 'A trial lacks the full requested sample population.');
                assert(mod(numel(ix), step) == 0, ...
                    'extract:Window', 'The explicit window must contain whole output bins.');
            end
            nBins = floor(numel(ix)/step);
            assert(nBins >= 2, 'extract:Bins', 'Each selected trial needs at least two complete bins.');
            discarded(tt) = numel(ix)-nBins*step;
            ix = ix(1:nBins*step);
            rawSamples(tt, :) = [ix(1), ix(end)];
            B{tt} = reshape(sum(reshape(full(double(D{tt}(:, ix))), ...
                nUnits, step, nBins), 2), nUnits, nBins);
            time{tt} = mean(reshape(t(ix), step, nBins), 1);
        end

        % Reader flags describe supplied labels, not audited acquisition groups.
        reader = struct();
        if isstruct(ne.Meta) && isfield(ne.Meta, 'ReaderProvenance')
            flags = ne.Meta.ReaderProvenance;
            for field = ["unitIdsProvided", "trialIdsProvided", "groupIdsProvided"]
                if isstruct(flags) && isfield(flags, field) && ...
                        isscalar(flags.(field)) && islogical(flags.(field))
                    reader.(field) = flags.(field);
                end
            end
        end
        phase = "unspecified";
        if isstruct(ne.Meta) && isfield(ne.Meta, 'Phase')
            phase = string(ne.Meta.Phase);
            assert(isscalar(phase) && ~ismissing(phase), ...
                'extract:Phase', 'Meta.Phase must be scalar text.');
        end
        keep = true(nTrials, 1);
        if ~isempty(p.conditions)
            keep = ismember(conditions, string(p.conditions));
        end
        assert(any(keep), 'extract:Trials', 'No requested conditions in %s/%s.', animal, session);
        provenance = struct('source', "NeuralEmbedding.D", 'unitIdentity', unitSource, ...
            'trialIdentity', trialSource, 'groupIdentity', groupSource, 'reader', reader, ...
            'originalRawBinWidthMs', 1000*dt, 'sourceIndex', ii, ...
            'selectedTrialRows', find(keep), 'rawSampleRange', rawSamples(keep, :), ...
            'discardedTrailingSamples', discarded(keep), 'window', p.window);
        records{ii} = struct('animal', animal, 'session', session, 'phase', phase, ...
            'counts', {B(keep)}, 'time', {time(keep)}, 'binWidthMs', binWidthMs, ...
            'unitIds', unitIds, 'area', area, 'trialIds', trialIds(keep), ...
            'groupIds', groupIds(keep), 'conditions', conditions(keep), ...
            'provenance', provenance, 'validationCaveat', ...
            "Acquisition overlap and chronological order remain unverified without an audited split registry.");
    end
    records = records(~cellfun(@isempty, records));
    assert(~isempty(records), 'extract:Sessions', 'No selected sessions.');
    sessions = vertcat(records{:});
end

function [ids, source] = identifiers(ids, n, uniqueRequired, prefix)
    source = "stored labels; physical identity unverified";
    if isempty(ids)
        ids = prefix+string((1:n)');
        source = "generated row identifiers; physical identity unknown";
    end
    ids = labels(ids, n, prefix);
    assert(~uniqueRequired || numel(unique(ids)) == n, 'extract:IDs', ...
        'Unit and trial identifiers must be unique within each session.');
end

function values = labels(values, n, fallback)
    if isempty(values)
        values = repmat(fallback, n, 1);
    end
    if isnumeric(values)
        assert(isreal(values) && all(isfinite(values(:))), ...
            'extract:IDs', 'Numeric labels must be finite and real.');
    end
    values = string(values(:));
    assert(numel(values) == n && ~any(ismissing(values) | strlength(strtrim(values)) == 0), ...
        'extract:Metadata', 'Provide one nonmissing label per corresponding unit or trial.');
end
