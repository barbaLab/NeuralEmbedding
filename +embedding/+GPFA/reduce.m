function [E, model] = reduce(D,p)
%REDUCE Count-trial fitting API. Returns the complete fitted model.
[model,out]=embedding.fit(D,'GPFA',p); E=out.latent;
end
