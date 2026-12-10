function tests = testHashing
    tests = functiontests(localfunctions);
end

function testFileKnownVectors(t)
    fixture = t.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture);
    file = fullfile(fixture.Folder, 'bytes.bin');
    values = {uint8([]), uint8('abc'), uint8(0:255), repmat(uint8('a'), 1, 1048577)};
    expected = ["e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", ...
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", ...
        "40aff2e9d2d8922e47afd4648e6967497158785fbd1da870e7110266bf944880", ...
        "4a3f0c0c213adea174f9a3d4c13177315b588bdb2e9c1012d3d0bf0453ca0f6a"];
    for ii = 1:numel(values)
        writeBytes(file, values{ii});
        t.verifyEqual(performance.fileHash(file), expected(ii));
        t.verifyEqual(performance.fileHash(string(file)), expected(ii));
    end
    t.verifyError(@()performance.fileHash(fullfile(fixture.Folder, 'missing')), 'performance:File');
end

function testSerializationRetained(t)
    fixture = t.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture);
    file = fullfile(fixture.Folder, 'serialized.bin');
    values = {[], uint8(0:255), [1 NaN Inf], struct('b', 2, 'a', 1), ...
        table([1; 2], ["a"; "b"]), sparse(eye(3)), {"nested", complex(1, 2)}};
    for ii = 1:numel(values)
        writeBytes(file, getByteStreamFromArray(values{ii}));
        t.verifyEqual(performance.hash(values{ii}, FieldOrder="asGiven"), performance.fileHash(file));
    end
    t.verifyNotEqual(performance.hash(single(1), FieldOrder="asGiven"), performance.hash(double(1), ...
        FieldOrder="asGiven"));
    t.verifyNotEqual(performance.hash([1 2], FieldOrder="asGiven"), performance.hash([1; 2], ...
        FieldOrder="asGiven"));
    t.verifyEqual(performance.hash(struct('b', 2, 'a', 1)), ...
        performance.hash(struct('a', 1, 'b', 2)));
end

function testFieldOrderOption(t)
% Sorted is the default and ignores field order, also inside cells; asGiven
% hashes the serialization unchanged; other values are rejected.
    b = struct('b', 2, 'a', 1);
    a = struct('a', 1, 'b', 2);
    t.verifyEqual(performance.hash({b}), performance.hash({a}));
    t.verifyEqual(performance.hash(b), performance.hash(b, FieldOrder="sorted"));
    t.verifyNotEqual(performance.hash(b, FieldOrder="asGiven"), performance.hash(a, FieldOrder="asGiven"));
    t.verifyEqual(performance.hash(b), performance.hash(a, FieldOrder="asGiven"));
    t.verifyError(@()performance.hash(b, FieldOrder="random"), 'MATLAB:validators:mustBeMember');
end

function testNativeFallback(t)
    bytes = uint8(0:255);
    t.verifyEqual(DataHash(bytes, 'SHA-256', 'bin', 'hex', 'ForceNative', true), ...
        char("40aff2e9d2d8922e47afd4648e6967497158785fbd1da870e7110266bf944880"));
    fixture = t.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture);
    file = fullfile(fixture.Folder, 'bytes.bin');
    writeBytes(file, bytes);
    t.verifyEqual(DataHash(file, 'SHA-256', 'file', 'hex', 'ForceNative', true), ...
        char(performance.fileHash(file)));
end

function testRejectsIncompatibleDependencyAfterPathChange(t)
    performance.internal.requireDataHash();
    fixture = t.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture);
    file = fullfile(fixture.Folder, 'DataHash.m');
    writeBytes(file, uint8(sprintf(['function h = DataHash(varargin)\n' ...
        'error(''fixture:LegacyDataHash'', ''Native hashing unavailable.'');\n' ...
        'end\n'])));
    t.applyFixture(matlab.unittest.fixtures.PathFixture(fixture.Folder));
    t.verifyError(@()performance.hash(1, FieldOrder="asGiven"), 'performance:DataHash');
end

function testEnvironmentRecordsLogicalProcessors(t)
    e = performance.environment();
    if ispc
        expected = str2double(getenv('NUMBER_OF_PROCESSORS'));
        t.verifyEqual(e.logicalCores, expected);
    else
        t.verifyTrue(isnan(e.logicalCores) || ...
            (e.logicalCores >= 1 && e.logicalCores == fix(e.logicalCores)));
    end
    t.verifyEqual(e.sourceManifestHash, performance.hash(e.sourceManifest));
end

function writeBytes(file, bytes)
    fid = fopen(file, 'wb');
    assert(fid >= 0);
    cleanup = onCleanup(@()fclose(fid)); %#ok<NASGU>
    assert(fwrite(fid, bytes, 'uint8') == numel(bytes));
end
