function term = frequencyNoiseTerm(precisionMean, rawPosteriorRate, priorRate)
% FREQUENCYNOISETERM Half expected squared residual weighted by noise precision.
%   Use the rate BEFORE variance-floor projection. A clipped posterior rate
%   no longer equals priorRate + half the expected squared residual.
    term = sum(precisionMean .* (rawPosteriorRate-priorRate));
end
