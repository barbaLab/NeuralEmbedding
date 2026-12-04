function [names, capabilities] = methods()
% METHODS Supported count-projection method names and their capabilities.
%   [names, capabilities] = embedding.methods() also returns one table row
%   per method. Code that must differ by method branches on these
%   capabilities, not on method names:
%     presmoothing  the fit accepts Gaussian presmoothing (smoothWidthMs > 0);
%                   latent-variable models need unsmoothed counts
    names = {'PCA', 'FA', 'GPFA', 'GPFA_BLOCKINV', 'GPFA_MGPLVM', 'GPFA_FREQUENCY'};
    if nargout > 1
        capabilities = table(string(names(:)), [true; false(numel(names)-1, 1)], ...
            'VariableNames', {'method', 'presmoothing'});
    end
end
