function prediction = taskTemplate(train, testRows)
% TASKTEMPLATE Training-only exact-time mean, no interpolation.
    d = size(train.trials(1).Z, 2);
    prediction = nan(size(testRows.Y));
    for k = 1:numel(testRows.targetTime)
        values = zeros(0, d);
        for j = 1:numel(train.trials)
            tr = train.trials(j);
            ix = find(abs(tr.timeSeconds-testRows.targetTime(k)) <= 1e-10 & tr.valid);
            values = [values;tr.Z(ix, :)];  %#ok<AGROW>
        end
        if ~isempty(values)
            prediction(k, :) = mean(values, 1);
        end
    end
end
