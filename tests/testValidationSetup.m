function tests = testValidationSetup
    tests = functiontests(localfunctions);
end

function testAllSupportedReleasesSelectCompatiblePython(t)
    info = struct('implementation', 'CPython', 'bits', 64, 'freeThreaded', false, ...
        'microsoftStore', false, 'machine', 'x86_64', 'minor', '3.13');
    if strcmp(computer('arch'), 'maca64'), info.machine = 'arm64'; end
    versions = ["3.13", "3.12", "3.11"];
    facts = cell(1,3);
    for ii = 1:3, facts{ii} = info; facts{ii}.minor = char(versions(ii)); end
    releases = ["2024a", "2024b", "2025a", "2025b", "2026a", "2026b"];
    expected = ["3.11", "3.12", "3.12", "3.12", "3.13", "3.13"];
    for ii = 1:numel(releases)
        plan = installation.validationEnvironment(releases(ii), "root", ["py313", "py312", "py311"], facts);
        t.verifyTrue(plan.reuse);
        t.verifyEqual(string(plan.python.minor), expected(ii));
    end
end

function testMissingRuntimePlansSeparateManagedEnvironments(t)
    plan = installation.validationEnvironment("2024a", "root", "missing", {[]});
    t.verifyFalse(plan.reuse);
    t.verifyEqual(plan.environment, string(fullfile('root', '.neuralembedding', 'validation', 'matlab-2024a')));
    plan = installation.validationEnvironment("2026b", "root", strings(0,1), {});
    t.verifyEqual(plan.environment, string(fullfile('root', '.neuralembedding', 'validation', 'matlab-2026b')));
    t.verifyError(@()installation.validationEnvironment("2027a", "root", strings(0,1), {}), 'installation:Release');
end
