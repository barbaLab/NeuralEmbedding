function figures = plot(report, varargin)
% plot Draw gramm validation panels from frozen report tables, without fitting.
%   See also reporting.plotEmbeddingValidation.
    figures = reporting.plotEmbeddingValidation(report, varargin{:});
end
