function E = project(D, model)
%PROJECT Apply a complete fitted GPFA model; GPFA uses posterior inference.
assert(isstruct(model) && isfield(model,'schemaVersion'),'embedding:Model','Supply a fitted model from embedding.fit.');
out=embedding.infer(model,D); E=out.latent;
end
