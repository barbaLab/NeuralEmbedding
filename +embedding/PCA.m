function [E, model, result] = PCA(D,p)
%PCA Count-trial convenience wrapper; use embedding.infer for new trials.
if nargin<2, p=struct(); end
[model,result]=embedding.fit(D,'PCA',p);
E=result.latent;
end
