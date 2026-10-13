function E = project(D, model)
%PROJECT Apply a complete fitted GPFA model; GPFA uses posterior inference.
%
%   DESCRIPTION
%       Apply a fitted GPFA model to new trials using posterior inference.
%
%   INPUTS:
%       D     — cell array of count trials
%       model — fitted GPFA model struct
%
%   OUTPUTS:
%       E — latent representation per trial
%
%   USAGE:
%       E = project(D, model);

    assert(isstruct(model) && isfield(model, 'schemaVersion'), ...
        'embedding:Model', 'Supply a fitted model from embedding.fit.');

    out = embedding.infer(model, D);
    E = out.latent;
end
