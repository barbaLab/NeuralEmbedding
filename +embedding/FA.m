function [E, model, result] = FA(D,p)
%FA Count-trial convenience wrapper; use embedding.infer for new trials.
if nargin<2, p=struct(); end
[model,result]=embedding.fit(D,'FA',p);
E=result.latent;
end
