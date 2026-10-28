function out = recordStage(action, value)
% RECORDSTAGE Optional scoped wall timers; nested stages are inclusive.
% reset,true enables a fresh collection; reset,false disables and clears.
% token=recordStage('fit'); clear token records the scope, including errors.
% rows=recordStage('get') reads the locked collection without resetting it.
%
%   A scope ends when its onCleanup token is cleared or leaves the caller,
%   including error unwinding. Timers use wall-clock seconds and do not touch
%   RNG state. Each MATLAB process has its own collection; cohort workers
%   export their collection in their unique timing sidecar.
%   Parent/nested rows overlap. Do not sum them as independent stage costs.
    persistent enabled rows
    if isempty(enabled)
        enabled = false;
        rows = cell(0, 2);
    end
    out = [];
    switch action
        case 'reset'
            enabled = logical(value);
            rows = cell(0, 2);
        case 'get'
            out = cell2table(rows, 'VariableNames', {'Stage', 'Seconds'});
        case 'append'
            if enabled
                rows(end+1, :) = {value{1}, toc(value{2})};
            end
        otherwise
            if enabled
                started = tic;
                out = onCleanup(@()performance.recordStage('append', {action, started}));
            end
    end
end
