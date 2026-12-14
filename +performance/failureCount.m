function count = failureCount(value)
% FAILURECOUNT Count failed scientific session-area records, not timing failures.
% Unknown output schemas return NaN instead of an invented success count.
% A validateNE run is read job by job (run.jobs and the records in run.results).
    count = NaN;
    if isstruct(value) && isscalar(value) && all(isfield(value, {'results', 'jobs'})) && ...
            iscell(value.results) && istable(value.jobs)
        count = 0;
        for j = 1:height(value.jobs)
            job = value.jobs(j, :);
            record = execution.internal.jobView(value.results{job.SessionIndex, job.AreaIndex}, job);
            bad = strlength(record.error) > 0 || ~isstruct(record.validation);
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
