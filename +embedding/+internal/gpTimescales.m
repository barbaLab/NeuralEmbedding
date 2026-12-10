function tau = gpTimescales(source, binWidth)
% GPTIMESCALES GP timescales of a fitted model, for every GPFA backend.
%   tau = embedding.internal.gpTimescales(model, binWidth) returns one
%   timescale per native latent (1 x q), in the unit of binWidth: pass
%   model.options.binWidthMs for milliseconds, or binWidthMs/1000 for
%   seconds. It returns [] for a model without GP timescales (PCA, FA).
%
%   tau = embedding.internal.gpTimescales(params, binWidth) does the same
%   for a bare parameter struct with a gamma field, such as a stored
%   restart.
%
%   Sources, in order:
%     params.gamma               classical GPFA (unitless squared-exponential
%                                rate; tau = binWidth ./ sqrt(gamma))
%     fitDiagnostics.timescaleMs the optional backends, which do not store
%                                gamma in params; rescaled from ms to the
%                                unit of binWidth
%
%   See also embedding.fitQuality, embedding.internal.epochDiagnostics.
    tau = [];
    if isfield(source, 'params')
        params = source.params;
    else
        params = source;
    end
    if isfield(params, 'gamma')
        tau = binWidth./sqrt(double(params.gamma(:)'));
    elseif isfield(source, 'fitDiagnostics') && isfield(source.fitDiagnostics, 'timescaleMs')
        tau = double(source.fitDiagnostics.timescaleMs(:)')*(binWidth/double(source.options.binWidthMs));
    end
end
