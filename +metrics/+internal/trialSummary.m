function tab = trialSummary(rows, mode)
% TRIALSUMMARY Aggregate point predictions within animal/session/trial keys.
%   Flow scores pool squared errors separately for each prediction horizon;
%   task scores report the fraction of correctly classified epochs.
    keys = rows.AnimalID+"/"+rows.SessionID+"/"+rows.TrialID;
    if strcmp(mode, 'flow')
        keys = keys+"/"+string(rows.HorizonSeconds);
    end
    [~, first, group] = unique(keys, 'stable');
    fields = {'AnimalID', 'SessionID', 'Phase', 'ConditionID', 'TrialID', 'OriginalTrialID', 'Fold'};
    fields = intersect(fields, rows.Properties.VariableNames, 'stable');
    tab = rows(first, fields);
    tab.NPoints = zeros(height(tab), 1);
    tab.Value = nan(height(tab), 1);
    if strcmp(mode, 'flow')
        tab.HorizonSeconds = rows.HorizonSeconds(first);
        tab.SSE = tab.NPoints;
        tab.PersistenceSSE = tab.NPoints;
    end
    for j = 1:height(tab)
        ix = group == j;
        tab.NPoints(j) = sum(ix);
        if strcmp(mode, 'flow')
            tab.SSE(j) = sum(rows.SquaredError(ix));
            tab.PersistenceSSE(j) = sum(rows.PersistenceSquaredError(ix));
            if tab.PersistenceSSE(j) > 0
                tab.Value(j) = 1-tab.SSE(j)/tab.PersistenceSSE(j);
            end
        else
            tab.Value(j) = mean(rows.TaskEpoch(ix) == rows.PredictedEpoch(ix));
        end
    end
end
