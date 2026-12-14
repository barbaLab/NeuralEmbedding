% TASK_RELIABILITY_WORKFLOW Audited observation-space task organization.
% This example requires normalized sessions with authoritative manifests.
% It never treats an outcome-sorted row index as acquisition chronology.
%
% Required session fields: counts (units x bins trial cells), time, animal,
% session, phase, trialManifest and unitManifest. See datareader.trialManifest
% and unitManifest for the contracts. Preserve all stored rows and express
% inclusion through selected_for_neural; do not trim the source table.
%
% payloads = datareader.sessionAreas(sessions(1));   % one payload per area
% [views,alignment,maximal] = datareader.ensembleViews(payloads,sessions(1).trialManifest);
% joint = views{end};                                % ensembleView "JOINT" when provenance allows
% common = views{1}.manifest;
% registry = embedding.splitRegistry(common,struct('OuterFolds',3,'InnerFolds',3,'Seed',1));
% assert(registry.status=="validated");
% result = metrics.taskReliability(joint,registry);
% in = metrics.fromEnsemble(joint);
% dispatched = metrics.evaluate(in,'taskReliability',struct('SplitRegistry',registry));
%
% % Existing nested embedding API accepts the very same registry, including
% % inner folds. Legacy callers without this option retain their behavior.
% cv = embedding.crossValidate(views{1}.counts,'PCA',[1 2], ...
%     struct('splitRegistry',registry,'trialIds',views{1}.trialKeys, ...
%     'fitOptions',struct('unitIds',views{1}.unitManifest.compound_unit_id)));
%
% % Repeated joint equal-count control, with paired native-area scores.
% [equal,selection] = metrics.ensembleControl(joint,'equalCount',15);
% areaControl = datareader.areaView(equal,views{1}.ensembleView);
% a = metrics.taskReliability(equal,registry);
% b = metrics.taskReliability(areaControl,registry);
%
% % Atomic/resumable execution; all results go to a NEW directory.
% options = struct('Profile','task_structure','EventShifts',20);
% cfg = execution.config(struct('engine',"taskStructure",'engineOptions',options));
% run = validateNE(sessions,cfg,'new_task_release');
%
% Study-specific configuration and adapters belong in the ignored custom/ folder.
% Unknown provenance produces explicit gates, not validated neural scores.
