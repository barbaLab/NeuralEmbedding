function assertValues(value)
% assertValues Reject handle state and captured functions at the worker boundary.
    if isstruct(value)
        fields = fieldnames(value);
        for ii = 1:numel(value)
            for jj = 1:numel(fields)
                execution.internal.assertValues(value(ii).(fields{jj}));
            end
        end
    elseif iscell(value)
        for ii = 1:numel(value)
            execution.internal.assertValues(value{ii});
        end
    elseif istable(value)
        execution.internal.assertValues(table2cell(value));
    else
        assert(isnumeric(value) || islogical(value) || ischar(value) || isstring(value) || ...
            iscategorical(value) || isdatetime(value) || isduration(value), ...
            'execution:WorkerValue', 'Worker data/configuration must contain values, without handle objects or functions.');
    end
end
