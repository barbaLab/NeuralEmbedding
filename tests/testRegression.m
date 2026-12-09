function tests = testRegression
% testRegression Golden-output regression suite for the Part B refactors.
%   Each test recomputes one case of tests/regression/regressionCases and
%   requires it to equal tests/regression/baseline/<case>.mat bit for bit
%   (isequaln), after the volatile fields listed in regressionCases are
%   removed. A pure refactor must pass unchanged; an intended numerical
%   change regenerates the baseline with generateRegressionBaseline in its
%   own reviewed commit.
%
%   Bit identity holds only for the MATLAB release and platform that wrote
%   the baseline (MANIFEST.json). Elsewhere, such as the R2024b CI job, the
%   tests are filtered (Incomplete) rather than compared with a tolerance.
    tests = functiontests(localfunctions);
end

function setupOnce(t)
    root = fileparts(fileparts(mfilename('fullpath')));
    folder = fullfile(root, 'tests', 'regression');
    t.applyFixture(matlab.unittest.fixtures.PathFixture( ...
        {root, fullfile(root, 'tests', 'fixtures'), folder}));
    t.TestData.folder = folder;
    t.TestData.manifest = jsondecode(fileread(fullfile(folder, 'MANIFEST.json')));
    cases = regressionCases();
    t.TestData.cases = cases;
end

function testManifestListsEveryCase(t)
    stored = t.TestData.manifest.cases;  % a cell when the cases' seed fields differ
    if ~iscell(stored)
        stored = num2cell(stored);
    end
    stored = string(cellfun(@(c)c.name, stored, 'UniformOutput', false));
    t.verifyEqual(sort(stored(:)), sort([t.TestData.cases.name]'));
end

function testCountModelsPCA(t)
    verifyCase(t, "countModels_PCA");
end

function testCountModelsFA(t)
    verifyCase(t, "countModels_FA");
end

function testCountModelsGPFA(t)
    verifyCase(t, "countModels_GPFA");
end

function testGPFAFrequency(t)
    verifyCase(t, "gpfaFrequency");
end

function testCrossValidate(t)
    verifyCase(t, "crossValidate");
end

function testCrossValidateGPFATrialScore(t)
    verifyCase(t, "crossValidateGPFA_trialScore");
end

function testCrossValidateGPFALeaveUnitOut(t)
    verifyCase(t, "crossValidateGPFA_leaveUnitOut");
end

function testMetricsRegistry(t)
    verifyCase(t, "metricsRegistry");
end

function testValidateNE(t)
    verifyCase(t, "validateNE");
end

function verifyCase(t, name)
    m = t.TestData.manifest;
    t.assumeEqual(string(version), string(m.matlabVersion), ...
        'Bit-identical comparison needs the MATLAB release that wrote the baseline.');
    t.assumeEqual(string(computer('arch')), string(m.computer), ...
        'Bit-identical comparison needs the platform that wrote the baseline.');
    c = t.TestData.cases([t.TestData.cases.name] == name);
    expected = load(fullfile(t.TestData.folder, 'baseline', name+".mat")).expected;
    actual = c.compute();
    differences = differingPaths(expected, actual, name, strings(0, 1));
    t.verifyEmpty(differences, sprintf('%d differing field(s); first ones:\n%s', ...
        numel(differences), strjoin(differences(1:min(end, 20)), newline)));
end

function p = differingPaths(a, b, at, p)
% Paths of every leaf where A and B differ, for the failure diagnostic.
    if isstruct(a) && isstruct(b) && isequal(size(a), size(b)) && ...
            isequal(sort(fieldnames(a)), sort(fieldnames(b)))
        for k = 1:numel(a)
            element = at;
            if numel(a) > 1
                element = at+"("+k+")";
            end
            for f = string(fieldnames(a))'
                p = differingPaths(a(k).(f), b(k).(f), element+"."+f, p);
            end
        end
    elseif iscell(a) && iscell(b) && isequal(size(a), size(b))
        for k = 1:numel(a)
            p = differingPaths(a{k}, b{k}, at+"{"+k+"}", p);
        end
    elseif istable(a) && istable(b) && height(a) == height(b) && ...
            isequal(a.Properties.VariableNames, b.Properties.VariableNames)
        for v = string(a.Properties.VariableNames)
            p = differingPaths(a.(v), b.(v), at+"."+v, p);
        end
        if ~isequaln(a.Properties, b.Properties)
            p(end+1, 1) = at+".Properties";
        end
    elseif isa(a, 'function_handle') && isa(b, 'function_handle')
        if ~strcmp(func2str(a), func2str(b))
            p(end+1, 1) = at;
        end
    elseif ~isequaln(a, b)
        p(end+1, 1) = at;
    end
end
