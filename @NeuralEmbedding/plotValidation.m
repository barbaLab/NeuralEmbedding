function figures = plotValidation(obj, varargin)
% PLOTVALIDATION Draw gramm figures from stored cross-validation results.
%   The reporting subsystem reads existing CV records and never refits.
    report = reporting.summarizeEmbeddingValidation(obj);
    figures = reporting.plotEmbeddingValidation(report, varargin{:});
end
