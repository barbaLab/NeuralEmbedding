function seq = sequence(Y)
%SEQUENCE Preserve trial boundaries for GPFA.
seq=repmat(struct('y',[],'T',0,'trialId',0),1,numel(Y));
for k=1:numel(Y)
    seq(k).y=Y{k}; seq(k).T=size(Y{k},2); seq(k).trialId=k;
end
end
