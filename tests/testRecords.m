function tests = testRecords
% TESTRECORDS Record ids, fingerprints and status (NE-SPEC-005, sections 2-3).
    tests = functiontests(localfunctions);
end

function s = session()
    stream = RandStream('mt19937ar', 'Seed', 7);
    counts = arrayfun(@(~)randi(stream, [0 4], 5, 10), (1:6)', 'UniformOutput', false);
    s = struct('animal', "a1", 'session', "s1", 'counts', {counts}, ...
        'time', {repmat({(0:9)*0.02}, 6, 1)}, 'binWidthMs', 20, ...
        'unitIds', "u"+string((1:5)'), 'area', ["A";"A";"A";"B";"B"], ...
        'trialIds', "t"+string((1:6)'), 'groupIds', "g"+string((1:6)'));
end

function r = build(varargin)
    source = struct('revision', "rev", 'manifestHash', "manifest");
    in = execution.recordInputs(session(), "A");
    r = execution.record("cv", struct('score', 1), 'Animal', "a1", 'Session', "s1", ...
        'Area', "A", 'Inputs', in, 'Options', struct('dimension', 2), 'Seed', 3, ...
        'Source', source, varargin{:});
end

function testIdIsDeterministicAndIgnoresTimeAndOrigin(t)
    a = build();
    pause(0.01);
    b = build('Origin', "run:abc");
    t.verifyEqual(a.id, b.id);
    t.verifyNotEqual(a.createdUTC, "");
    t.verifyEqual(b.origin, "run:abc");
    t.verifyEqual(a.payload, struct('score', 1));
    t.verifyEqual(a.optionsHash, performance.hash(struct('dimension', 2)));
end

function testIdChangesWithEveryIdentityField(t)
    base = build().id;
    other = session();
    other.counts{1}(1) = other.counts{1}(1)+1;
    variants = {build('Options', struct('dimension', 3)), build('Seed', 4), ...
        build('Parents', "p1"), build('Inputs', execution.recordInputs(other, "A")), ...
        build('Source', struct('revision', "rev2", 'manifestHash', "manifest"))};
    for k = 1:numel(variants)
        t.verifyNotEqual(variants{k}.id, base);
    end
    m = execution.record("model", struct(), 'Source', struct('revision', "rev", 'manifestHash', "m"));
    c = execution.record("cv", struct(), 'Source', struct('revision', "rev", 'manifestHash', "m"));
    t.verifyNotEqual(m.id, c.id);
end

function testInputsFingerprintThePopulation(t)
    s = session();
    a = execution.recordInputs(s, "A");
    t.verifyEqual(a.population.unitIds, "u"+string((1:3)'));
    all = execution.recordInputs(s, "all");
    t.verifyEqual(numel(all.population.unitIds), 5);
    e = execution.recordInputs(s, "A", 'Events', struct('Ts', 1), 'Metadata', struct('Phase', "x"));
    t.verifyEqual(e.eventsHash, performance.hash(struct('Ts', 1)));
    t.verifyTrue(isfield(e, 'metadataHash'));
    s.counts{2}(5, 1) = s.counts{2}(5, 1)+1;  % area B only
    t.verifyEqual(execution.recordInputs(s, "A"), a);
end

function testStatusCurrentStaleAndUnverifiable(t)
    r = build();
    s = session();
    t.verifyEqual(execution.recordStatus(r, execution.recordInputs(s, "A")), "current");
    s.trialIds(1) = "renamed";
    t.verifyEqual(execution.recordStatus(r, execution.recordInputs(s, "A")), "stale");
    current = execution.recordInputs(session(), "A");
    t.verifyEqual(execution.recordStatus(r, current, ["current" "stale"]), "stale");
    t.verifyEqual(execution.recordStatus(r, current, "unverifiable"), "unverifiable");
    r.environment.release = "R1999a";
    t.verifyEqual(execution.recordStatus(r, current), "unverifiable");
end

function testValidationAndDefaultSource(t)
    t.verifyError(@()execution.record("bogus", 1), 'MATLAB:validators:mustBeMember');
    t.verifyError(@()build('Origin', "elsewhere"), 'execution:RecordOrigin');
    r = execution.record("metric", 1);
    t.verifyEqual(r.source.revision, performance.sourceRevision());
    t.verifyEqual(r.environment, struct('release', string(version('-release')), 'platform', string(computer)));
end

function ne = object()
    stream = RandStream('mt19937ar', 'Seed', 11);
    D = arrayfun(@(~)randi(stream, [0 5], 6, 24), (1:8)', 'UniformOutput', false);
    data = datareader.read(D, struct('fs', 50, 'animal', "a1", 'session', "s1", ...
        'area', repelem(["A"; "B"], 3), 'condition', repmat(["Success"; "Failure"], 4, 1), ...
        'unitIds', "unit"+string((1:6)'), 'trialIds', "trial"+string((1:8)'), ...
        'groupIds', "group"+string((1:8)')));
    ne = NeuralEmbedding(data, 'fitOptions', struct('dimension', 1));
end

function [cv, model, other] = objectRecords(ne)
    source = struct('revision', "rev", 'manifestHash', "m");
    s = extract.fromNE(ne);
    cv = execution.record("cv", 1, 'Area', "A", 'Inputs', execution.recordInputs(s, "A"), ...
        'Options', struct('method', "PCA"), 'Source', source);
    model = execution.record("model", 2, 'Area', "A", 'Inputs', execution.recordInputs(s, "A"), ...
        'Options', struct('method', "PCA", 'dimension', 2), 'Parents', cv.id, 'Source', source);
    other = execution.record("cv", 3, 'Area', "B", 'Inputs', execution.recordInputs(s, "B", ...
        'Metadata', ne.Meta), 'Options', struct('method', "FA"), 'Source', source);
end

function testStoreIsIdempotentAndFilters(t)
    ne = object();
    [cv, model, other] = objectRecords(ne);
    t.verifyEqual(ne.addRecords({cv, model, other}), [cv.id, model.id, other.id]);
    t.verifyEmpty(ne.addRecords(cv));
    R = ne.Results;
    t.verifyEqual(R.id, [cv.id; model.id; other.id]);
    t.verifyEqual(R.status, repmat("current", 3, 1));
    t.verifyEqual(R.method, ["PCA"; "PCA"; "FA"]);
    t.verifyEqual(R.dimension(2), 2);
    t.verifyEqual(numel(ne.records('Kind', "cv")), 2);
    t.verifyEqual(numel(ne.records('Area', "A", 'Method', "PCA")), 2);
    t.verifyEqual(ne.record(model.id), model);
    ne.removeRecords(other.id);
    t.verifyEqual(height(ne.Results), 2);
    t.verifyError(@()ne.record(other.id), 'NeuralEmbedding:RecordNotFound');
    t.verifyError(@()ne.addRecords(struct('id', "x")), 'NeuralEmbedding:Record');
end

function testDataChangesMakeExactlyDependentRecordsStale(t)
    ne = object();
    [cv, model, other] = objectRecords(ne);
    ne.addRecords({cv, model, other});
    before = {cv, model, other};
    ne.aMask = "B";
    ne.cMask = "Failure";
    t.verifyEqual(ne.Results.status, repmat("current", 3, 1));
    ne.UnitIds(1) = "renamed";  % a unit of area A
    [list, status] = ne.records();
    t.verifyEqual(status, ["stale"; "stale"; "current"]);
    t.verifyEqual(list, before');  % reading never edits a record
    t.verifyEqual(numel(ne.records('Status', "stale")), 2);
    ne.Meta.Phase = "later";  % metadata fingerprinted only by the area B record
    t.verifyEqual(ne.Results.status(3), "stale");
end

function testUnverifiableAndSaveLoad(t)
    ne = object();
    [cv, model] = objectRecords(ne);
    cv.environment.release = "R1999a";
    ne.addRecords({cv, model});
    t.verifyEqual(ne.Results.status, ["unverifiable"; "unverifiable"]);
    file = [tempname '.mat'];
    cleanup = onCleanup(@()delete(file)); %#ok<NASGU>
    save(file, 'ne');
    loaded = load(file);
    [a, sa] = ne.records();
    [b, sb] = loaded.ne.records();
    t.verifyEqual(b, a);
    t.verifyEqual(sb, sa);
end
