function rows = supervisedRows(in, p, task, horizon)
    rows = struct('X', [], 'Y', [], 'weight', [], 'trial', [], 'time', [], 'targetTime', [], 'targetRow', ...
        [], 'label', []);
    for j = 1:numel(in.trials)
        tr = in.trials(j);
        [~, window, dt] = metrics.internal.grid(tr, p);
        if strcmp(task, 'flow')
            bins = horizon/dt;
            assert(abs(bins-round(bins)) < 1e-8 && round(bins) >= 1, 'metrics:Options', ...
                'Horizons must be positive integer sampling intervals.');
            bins = round(bins);
            ix = (1:size(tr.Z, 1)-bins)';
            good = false(size(ix));
            for k = 1:numel(ix)
                good(k) = window(k) && window(k+bins) && all(tr.valid(k:k+bins));
            end
            ix = ix(good);
            target = ix+bins;
            Y = tr.Z(target, :);
            label = [];
        else
            assert(~isempty(tr.TaskEpoch), 'metrics:Insufficient', 'Prespecified TaskEpoch labels are required.');
            ix = find(window & tr.valid);
            target = ix;
            [ok, label] = ismember(tr.TaskEpoch(ix), string(p.ClassNames));
            assert(all(ok), 'metrics:Labels', 'Observed TaskEpoch outside prespecified ClassNames.');
            Y = full(sparse((1:numel(ix))', label, 1, numel(ix), numel(p.ClassNames)));
        end
        if isempty(ix)
            continue;
        end
        n = numel(ix);
        rows.X = [rows.X;tr.Z(ix, :)]; rows.Y = [rows.Y;Y]; rows.weight = [rows.weight;ones(n, 1)/n];  %#ok<AGROW>
        rows.trial = [rows.trial;repmat(j, n, 1)]; rows.time = [rows.time;tr.timeSeconds(ix)];  %#ok<AGROW>
        rows.targetTime = [rows.targetTime;tr.timeSeconds(target)]; rows.targetRow = [rows.targetRow;target]; rows.label = [rows.label;label];  %#ok<AGROW>
    end
    assert(~isempty(rows.X), 'metrics:Insufficient', ...
        'No within-trial valid supervised rows at this horizon/window.');
end
