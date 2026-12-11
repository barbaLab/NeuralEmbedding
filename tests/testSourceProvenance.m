function tests = testSourceProvenance
    tests = functiontests(localfunctions);
end

function testMaintainedRuntimeCoverage(t)
    manifest = performance.sourceManifest();
    required = ["python/ne_gpfa_bridge/blockinv_backend.py", ...
        "python/ne_gpfa_bridge/mgplvm_backend.py", "python/ne_gpfa_bridge/dependency-lock.json", ...
        "python/requirements-gpfa.txt", "external/fast-mdlag/NE_SOURCE_LOCK.json", ...
        "external/fast-mdlag/mDLAG/core_mdlag/em_mdlag_freq.m"];
    t.verifyTrue(all(ismember(required, manifest.path)));
    t.verifyFalse(any(contains(manifest.path, [".gpfa-dev/", "deprecated/", "__pycache__/"]), 'all'));
    t.verifyEqual(performance.sourceRevision(), performance.hash(manifest, FieldOrder="asGiven"));
end

function testRuntimeMutationsInvalidateRevision(t)
    root = tempname;
    cleanup = onCleanup(@()removeFixture(root));
    names = ["python/ne_gpfa_bridge/common.py", ...
        "external/fast-mdlag/mDLAG/core_mdlag/inferX_freq.m", ...
        "python/ne_gpfa_bridge/dependency-lock.json"];
    for name = names
        writeText(fullfile(root, name), 'initial source');
    end
    writeText(fullfile(root, '.gpfa-dev', 'inspection.m'), 'ignored');
    baseline = performance.sourceRevision(root);
    writeText(fullfile(root, '.gpfa-dev', 'inspection.m'), 'ignored edits must not invalidate');
    t.verifyEqual(performance.sourceRevision(root), baseline);
    for name = names
        before = performance.sourceRevision(root);
        writeText(fullfile(root, name), 'changed runtime source plus extra bytes');
        t.verifyNotEqual(performance.sourceRevision(root), before);
    end
end

function testNativeLockRejectsModifiedSource(t)
    root = tempname;
    cleanup = onCleanup(@()removeFixture(root));
    name = 'mDLAG/core_mdlag/em_mdlag_freq.m';
    file = fullfile(root, name);
    writeText(file, sprintf('original\n'));
    entry = struct('path', name, 'sha256', performance.fileHash(file));
    lock = struct('commit', 'fixture', 'files', entry);
    writeText(fullfile(root, 'NE_SOURCE_LOCK.json'), jsonencode(lock));
    info = embedding.internal.frequencyDependency(root);
    t.verifyTrue(info.sourceVerified);
    writeText(file, sprintf('original\r\n'));
    t.verifyTrue(embedding.internal.frequencyDependency(root).sourceVerified);
    writeText(file, 'modified');
    t.verifyError(@()embedding.internal.frequencyDependency(root), 'embedding:Dependency');
end

function writeText(file, value)
    folder = fileparts(file);
    if ~isfolder(folder)
        mkdir(folder);
    end
    fid = fopen(file, 'w');
    cleanup = onCleanup(@()fclose(fid));
    fprintf(fid, '%s', value);
end

function testSetupFailureRestoresPath(t)
    root = tempname;
    oldPath = path;
    cleanup = onCleanup(@()restoreFixturePath(root, oldPath));
    writeText(fullfile(root, 'mex.m'), sprintf( ...
        'function mex(varargin)\nerror(''fixture:Compiler'', ''compiler unavailable'');\nend\n'));
    addpath(root, '-begin');
    scopedPath = path;
    t.verifyError(@()installation.setupFrequencyGPFA(true), 'fixture:Compiler');
    t.verifyEqual(path, scopedPath);
    info = installation.setupFrequencyGPFA();
    t.verifyFalse(info.mexUsed);
    t.verifyEqual(path, scopedPath);
end

function restoreFixturePath(root, oldPath)
    path(oldPath);
    removeFixture(root);
end

function removeFixture(root)
    assert(strcmpi(fileparts(root), strip(tempdir, 'right', filesep)));
    if isfolder(root)
        rmdir(root, 's');
    end
end

