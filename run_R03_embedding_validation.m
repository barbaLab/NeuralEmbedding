function run = run_R03_embedding_validation(outputDirectory,cfg,sourceFile)
%RUN_R03_EMBEDDING_VALIDATION Entry point for the validated-row R03 NE object.
% Example: run_R03_embedding_validation('C:/.../new_validation_run',cfg)
% Run after adding this revised repository to the MATLAB path.
if nargin<2 || isempty(cfg)
    cfg=embedding.r03Config();
    cfg.foldMode='random'; % Original acquisition order is absent from this file.
end
if nargin<3, sourceFile='C:/Users/fedba/Documents/MATLAB/NE_prepost_gpfa.mat'; end
assert(~isfolder(outputDirectory) && ~isfile(outputDirectory),'embedding:Output','Choose a new output directory.');
loaded=load(sourceFile,'NE_');
assert(isfield(loaded,'NE_'),'embedding:NEInput','Expected NE_ in the supplied MAT file.');
run=buildNEobject_R03LesionStudy_revised(loaded.NE_,[],outputDirectory,cfg);
run.sourceFile=sourceFile;
save(fullfile(outputDirectory,'run.mat'),'run','-v7.3');
end
