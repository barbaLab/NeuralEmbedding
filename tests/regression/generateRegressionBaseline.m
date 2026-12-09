function manifest = generateRegressionBaseline()
% GENERATEREGRESSIONBASELINE Write the golden outputs used by testRegression.
%   manifest = generateRegressionBaseline() computes every case in
%   regressionCases and writes baseline/<case>.mat and MANIFEST.json next to
%   this file. Run it only to start a baseline (R0) or after a reviewed,
%   intended numerical change; a pure refactor must pass testRegression
%   against the existing baseline instead.
%
%   It refuses to run when tracked source files have uncommitted changes, so
%   the recorded commit is the code that produced the outputs.
%
%   See also regressionCases, testRegression.
    here = fileparts(mfilename('fullpath'));
    root = fileparts(fileparts(here));
    previous = path;
    cleanup = onCleanup(@()path(previous));  %#ok<NASGU>
    addpath(root, fullfile(root, 'tests', 'fixtures'), here);

    [status, dirty] = system(sprintf('git -C "%s" status --porcelain --untracked-files=no', root));
    assert(status == 0, 'regression:Git', 'git is required to record the generating commit.');
    assert(isempty(strtrim(dirty)), 'regression:Dirty', ...
        'Commit or stash tracked changes before generating the baseline:\n%s', dirty);
    [~, commit] = system(sprintf('git -C "%s" rev-parse HEAD', root));

    folder = fullfile(here, 'baseline');
    if ~isfolder(folder)
        mkdir(folder);
    end
    cases = regressionCases();
    entries = cell(numel(cases), 1);
    for k = 1:numel(cases)
        expected = cases(k).compute();  %#ok<NASGU>
        file = cases(k).name+".mat";
        save(fullfile(folder, file), 'expected', '-v7');
        entries{k} = struct('name', cases(k).name, 'file', "baseline/"+file, 'seeds', cases(k).seeds);
    end
    manifest = struct('generatingCommit', strtrim(commit), ...
        'matlabVersion', version, 'computer', computer('arch'), ...
        'cases', {entries}, ...
        'comparison', "bit-identical (isequaln) after removing the fields listed in regressionCases>volatileFields");
    fid = fopen(fullfile(here, 'MANIFEST.json'), 'w');
    closer = onCleanup(@()fclose(fid));
    fprintf(fid, '%s\n', jsonencode(manifest, 'PrettyPrint', true));
end
