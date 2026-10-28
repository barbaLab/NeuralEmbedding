function [result, valid] = computeMetrics(obj, name, varargin)
% COMPUTEMETRICS Evaluate a versioned metric and retain its complete result.
% Legacy M helpers are archived. Unknown metrics/options fail explicitly.
    retired = ["arclength", "arc", "length", "len", "alignment", "align", "dprime", "d_prime", "d-prime"];
    assert(~any(strcmpi(name, retired)), 'metrics:Deprecated', ...
        'This metric API is archived; see deprecated/README.md for replacements and differences.');
    metrics.registry(name);  % Validate before adapting the fitted object.
    result = metrics.evaluate(obj.metricInput(), name, varargin{:});
    valid = result.valid;
    keys = strings(size(obj.MetricResults));
    for k = 1:numel(keys)
        keys(k) = string(obj.MetricResults{k}.CacheKey);
    end
    ix = find(keys == result.CacheKey, 1);
    if isempty(ix)
        obj.MetricResults{end+1} = result;
    else
        obj.MetricResults{ix} = result;
    end
end
