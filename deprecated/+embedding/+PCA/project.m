function E = project(D, model)
%PROJECT Apply a complete fitted PCA model.
%
%   DESCRIPTION
%       Apply a fitted PCA model to new trials using posterior inference.
%
%   INPUTS:
%       D     — cell array of count trials
%       model — fitted PCA model struct
%
%   OUTPUTS:
%       E — latent (principal component) representation per trial
%
%   USAGE:
%       E = project(D, model);

    assert(isstruct(model) && isfield(model, 'schemaVersion'), ...
        'embedding:Model', 'Supply a fitted model from embedding.fit.');

    out = embedding.infer(model, D);
    E = out.latent;
end
