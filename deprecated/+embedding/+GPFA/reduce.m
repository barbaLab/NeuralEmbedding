function [E, model] = reduce(D, p)
%REDUCE Count-trial fitting API. Returns the complete fitted model.
%
%   DESCRIPTION
%       Fit GPFA to count trials and return the fitted model along with
%       the latent representation.
%
%   INPUTS:
%       D — cell array of count trials
%       p — parameter struct
%
%   OUTPUTS:
%       E     — latent representation per trial
%       model — fitted GPFA model struct
%
%   USAGE:
%       [E, model] = reduce(D, p);

    [model, out] = embedding.fit(D, 'GPFA', p);
    E = out.latent;
end
