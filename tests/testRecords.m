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
