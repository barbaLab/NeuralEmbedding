function p = CVReconstruction()
p=struct('dims',1:5,'outerFolds',5,'innerFolds',3,'seed',1, ...
    'foldMode','blocked','fitOptions',struct(),'groupIds',[],'useParallel',false);
end
