% TASK_RELIABILITY_WORKFLOW Audited observation-space task organization.
% This example requires normalized sessions with authoritative manifests.
% It never treats an outcome-sorted row index as acquisition chronology.
%
% Required session fields: counts (units x bins trial cells), time, animal,
% session, phase, trialManifest and unitManifest. See datareader.trialManifest
% and unitManifest for the contracts. Preserve all stored rows and express
% inclusion through selected_for_neural; do not trim the source table.
%
% [rfa,s1] = datareader.sessionAreas(sessions(1));
% [views,alignment,maximal] = datareader.ensembleViews(rfa,s1,sessions(1).trialManifest);
% common = views{1}.manifest;
% registry = embedding.splitRegistry(common,struct('OuterFolds',3,'InnerFolds',3,'Seed',1));
% assert(registry.status=="validated");
% result = metrics.taskReliability(views{3},registry);
% in = metrics.fromEnsemble(views{3});
% dispatched = metrics.evaluate(in,'taskReliability',struct('SplitRegistry',registry));
%
% % Existing nested embedding API accepts the very same registry, including
% % inner folds. Legacy callers without this option retain their behavior.
% cv = embedding.crossValidate(views{1}.counts,'PCA',[1 2], ...
%     struct('splitRegistry',registry,'trialKeys',views{1}.trialKeys, ...
%     'fitOptions',struct('unitIds',views{1}.unitManifest.compound_unit_id)));
%
% % Repeated joint equal-count control, with paired native-area scores.
% [joint,selection] = metrics.ensembleControl(views{3},'equalCount',15);
% rfaControl = datareader.areaView(joint,'RFA');
% a = metrics.taskReliability(joint,registry);
% b = metrics.taskReliability(rfaControl,registry);
%
% % Atomic/resumable execution; all results go to a NEW directory.
% options = struct('Profile','task_structure','EventShifts',20);
% run = execution.runTaskStructure(sessions,'new_task_release',options);
%
% User-specific R03 configuration belongs in ignored custom/:
% cfg = r03DynamicsConfig();
% run = run_R03_neuraldynamics('new_r03_audit',cfg);
% Unknown provenance produces explicit gates, not validated neural scores.
