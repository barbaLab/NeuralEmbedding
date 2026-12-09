function count = failureCount(value)
% FAILURECOUNT Count failed scientific session-area records, not timing failures.
% Unknown output schemas return NaN instead of an invented success count.
    count = NaN;
    if isstruct(value) && isscalar(value) && isfield(value, 'results') && iscell(value.results)
        count = 0;
        for j = 1:numel(value.results)
            record = value.results{j};
            bad = false;
            if ~isstruct(record) || ~isfield(record, 'error')
                count = NaN;
                return
            end
            bad = ~isempty(record.error);
            if isstruct(record.validation) && isfield(record.validation, 'summary')
                summary = record.validation.summary;
                if ismember('stage', summary.Properties.VariableNames)
                    summary = summary(summary.stage ~= "inner", :);  % outer-fold performance rows
                end
                bad = bad || any(strlength(string(summary.error)) > 0);
            end
            for f = string(fieldnames(record.models))'
                bad = bad || ~isempty(record.models.(f).error);
            end
            count = count+bad;
        end
    end
end
