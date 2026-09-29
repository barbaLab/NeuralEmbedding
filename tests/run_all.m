function results = run_all(outputDirectory)
%RUN_ALL Run meaningful numerical and integration tests; export diagnostics.
if nargin<1, outputDirectory=fullfile(tempdir,'neuralembedding_tests'); end
if ~isfolder(outputDirectory), mkdir(outputDirectory); end
root=fileparts(fileparts(mfilename('fullpath'))); addpath(root);
results=runtests(fullfile(root,'tests','testEmbedding.m'));
disp(table(results));
save(fullfile(outputDirectory,'test_results.mat'),'results');
writetable(table(results),fullfile(outputDirectory,'test_results.csv'));
assert(all([results.Passed]),'embedding:Tests','Some tests failed or were incomplete.');
end
