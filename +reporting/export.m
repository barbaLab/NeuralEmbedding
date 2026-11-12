function manifest = export(report, figures, folder, varargin)
% export Save validation tables and figures into a new report directory.
%   See also reporting.exportEmbeddingValidation.
    manifest = reporting.exportEmbeddingValidation(report, figures, folder, varargin{:});
end
