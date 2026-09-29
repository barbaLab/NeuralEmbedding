function [E, model, result] = GPFA(D,p)
%GPFA Count-trial convenience wrapper; use embedding.infer for new trials.
if nargin<2, p=struct(); end
[model,result]=embedding.fit(D,'GPFA',p);
E=result.latent;
end
