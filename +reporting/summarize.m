function report = summarize(input, varargin)
% summarize Build frozen validation tables; accepts the existing reporting options.
%   See also reporting.summarizeEmbeddingValidation.
    report = reporting.summarizeEmbeddingValidation(input, varargin{:});
end
