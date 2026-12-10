function a = points(in, p, needVelocity)
% POINTS Assemble keyed trajectory rows with equal total weight per valid trial.
%   Optional velocities retain their validity masks. The two-entry cache
%   stores point maps, not pairwise distance matrices.
    if nargin < 3
        needVelocity = false;
    end
    persistent cachedKeys cachedPoints
    if isempty(cachedKeys)
        cachedKeys = strings(0, 1);
        cachedPoints = {};
    end
    key = performance.hash({in.trials, p.Window, p.PoolConditions, p.AdditionalSmoothingSeconds, ...
        needVelocity}, FieldOrder="asGiven");
    hit = find(cachedKeys == key, 1);
    if ~isempty(hit)
        a = cachedPoints{hit};
        return;
    end
    a = struct('Z', [], 'V', [], 'weight', [], 'time', [], 'trial', [], 'original', strings(0, 1), ...
        'population', strings(0, 1), 'pointID', strings(0, 1), 'rows', [], 'valid', false(0, ...
            1), 'eligible', false(0, 1), 'speed', []);
    for r = 1:numel(in.trials)
        tr = in.trials(r);
        [w, window] = metrics.internal.grid(tr, p);
        if needVelocity
            [V, vvalid, Z] = metrics.internal.derivative(tr, p);
        else
            V = nan(size(tr.Z));
            vvalid = tr.valid;
            Z = tr.Z;
            if p.AdditionalSmoothingSeconds > 0
                [~, ~, Z] = metrics.internal.derivative(tr, p);
            end
        end
        ix = find(window);
        n = numel(ix);
        ok = tr.valid(ix) & vvalid(ix);
        % Normalize within trial before the final normalization across trials.
        weights = zeros(n, 1);
        if any(ok)
            weights(ok) = w(ix(ok))/sum(w(ix(ok)));
        end
        original = tr.AnimalID+"/"+tr.SessionID+"/"+tr.OriginalTrialID;
        population = tr.AnimalID+"/"+tr.SessionID;
        if ~p.PoolConditions
            population = population+"/"+tr.ConditionID;
        end
        a.Z = [a.Z;Z(ix, :)]; a.V = [a.V;V(ix, :)]; a.weight = [a.weight;weights];  %#ok<AGROW>
        a.time = [a.time;tr.timeSeconds(ix)]; a.trial = [a.trial;repmat(r, n, 1)]; a.rows = [a.rows;ix];  %#ok<AGROW>
        a.original = [a.original;repmat(original, n, 1)]; a.population = [a.population;repmat(population, n, 1)];  %#ok<AGROW>
        a.pointID = [a.pointID;tr.AnimalID+"/"+tr.SessionID+"/"+tr.TrialID+"/"+string(ix)];  %#ok<AGROW>
        a.valid = [a.valid;ok]; a.eligible = [a.eligible;tr.valid(ix)];  %#ok<AGROW>
    end
    a.speed = sqrt(sum(a.V.^2, 2));
    if sum(a.weight) > 0
        a.weight = a.weight/sum(a.weight);
    end
    % Canonical stable tie order, independent of input trial ordering.
    [~, order] = sort(a.pointID);
    for f = string(fieldnames(a))'
        a.(f) = a.(f)(order, :);
    end
    % Cache only two point maps (typically states and derivatives), never pairs.
    cachedKeys = [cachedKeys;key];
    cachedPoints{end+1} = a;
    if numel(cachedKeys) > 2
        cachedKeys = cachedKeys(end-1:end);
        cachedPoints = cachedPoints(end-1:end);
    end
end
