function verify_workflows(repo,outDir)
% Documentation audit: bounded synthetic checks; no study data.
originalPath=path; cleanup=onCleanup(@()path(originalPath)); %#ok<NASGU>
restoredefaultpath; addpath(repo); addpath(fullfile(repo,'examples'));
if ~isfolder(outDir), mkdir(outDir); end
env=struct('matlab',version,'computer',computer,'products',{ver}, ...
    'startedUTC',char(datetime('now','TimeZone','UTC')),'sourceRevision',metrics.sourceRevision());
writeJson(fullfile(outDir,'environment.json'),env);
result=embedding_workflow();
assert(result.model.schemaVersion==2 && result.model.fitDiagnostics.converged);
ne=result.object;
ne.Animal="synthetic"; ne.Session="documentation";
ne.Meta.MetricMetadata=struct('Phase',"simulation");
metric=ne.computeMetrics('trajectoryLength'); assert(metric.valid);
objects={ne,ne}; % A collection; handle aliasing is not independent replication.
before=ne.E; fitBefore=ne.Model{1}.fitTimeUTC;
save(fullfile(outDir,'objects.mat'),'objects','-v7.3');
loaded=load(fullfile(outDir,'objects.mat'),'objects'); restored=loaded.objects{1};
assert(isequaln(restored.E,before));
assert(strcmp(restored.Model{1}.fitTimeUTC,fitBefore));
assert(isequaln(restored.MetricResults{1}.value,metric.value));
restored.findEmbedding('PCA',true);
assert(isequaln(restored.E,before));
again=restored.computeMetrics('trajectoryLength'); assert(isequaln(again.value,metric.value));
model=result.model; D=result.data.counts; ids=result.data.unitIds;
save(fullfile(outDir,'functional.mat'),'model','D','ids','-v7.3');
saved=load(fullfile(outDir,'functional.mat'));
inference=embedding.infer(saved.model,saved.D,[],saved.ids);
assert(isequaln(inference.latent,result.latent.latent));
manifest=metrics.export({metric},fullfile(outDir,'metric_export')); %#ok<NASGU>
suite=[testsuite(fullfile(repo,'tests','testFramework.m')), ...
       testsuite(fullfile(repo,'tests','testMetricEdgeCases.m')), ...
       testsuite(fullfile(repo,'tests','testNeuralDynamics.m'))];
results=run(suite); tab=table(results);
writetable(tab,fullfile(outDir,'test_results.csv'));
save(fullfile(outDir,'test_results.mat'),'results');
summary=struct('scope','Synthetic software verification; no biological validation', ...
    'workflow','embedding_workflow','workflowPassed',true, ...
    'objectCollectionRoundTripPassed',true,'functionalRoundTripPassed',true, ...
    'postLoadProjectionAndMetricPassed',true,'metricExportPassed',true, ...
    'passed',sum([results.Passed]),'failed',sum([results.Failed]), ...
    'incomplete',sum([results.Incomplete]),'sourceRevision',metrics.sourceRevision(), ...
    'completedUTC',char(datetime('now','TimeZone','UTC')));
writeJson(fullfile(outDir,'summary.json'),summary);
assert(all([results.Passed]),'documentation:Tests','Selected checks did not all pass.');
disp(summary);
end
function writeJson(file,value)
fid=fopen(file,'w'); assert(fid>=0); c=onCleanup(@()fclose(fid)); %#ok<NASGU>
fwrite(fid,jsonencode(value,'PrettyPrint',true),'char');
end
