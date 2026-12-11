function registry = splitRegistry(manifest, options)
% SPLITREGISTRY Keyed nested trial-group CV, independent of saved row order.
%   R = embedding.splitRegistry(T,options) retains the natural eligible
%   population. Groups union physical trial identities AND supplied overlap
%   groups. Outcome histograms guide assignment, without balancing outcomes
%   or requiring both outcomes in a fold. All ensemble views reuse R.
%
%   Options: OuterFolds/InnerFolds (3), Seed (1), Stratify (true), Mode
%   ('grouped', verified 'chronological' or 'stratifiedOutcomeGroup'),
%   OutcomeFallback ('blocked' or explicit 'grouped'), MinTrainGroups (2),
%   MinTestGroups (1), AllowProvisional (false). These minima are numerical
%   feasibility, not sufficient evidence for animal-level inference.
%
%   FOLDS exports train/test roles for outer and training-contained inner
%   splits. Missing independent groups produce unsupported plans/reasons.
%   No group duplication, global count matching or outcome trimming occurs.
    if nargin < 2
        options = struct();
    end
    d = struct('OuterFolds', 3, 'InnerFolds', 3, 'Seed', 1, 'Stratify', true, ...
        'Mode', 'grouped', 'MinTrainGroups', 2, 'MinTestGroups', 1, 'AllowProvisional', false, 'OutcomeFallback', 'blocked');
    assert(isempty(setdiff(fieldnames(options), fieldnames(d))), 'embedding:RegistryOptions', ...
        'Unknown split option.');
    for f = string(fieldnames(d))'
        if ~isfield(options, f)
            options.(f) = d.(f);
        end
    end
    for f = ["OuterFolds", "InnerFolds"]
        validateattributes(options.(f), {'numeric'}, {'scalar', 'integer', '>=', 2});
    end
    for f = ["MinTrainGroups", "MinTestGroups"]
        validateattributes(options.(f), {'numeric'}, {'scalar', 'integer', 'positive'});
    end
    validateattributes(options.Seed, {'numeric'}, {'scalar', 'integer', 'nonnegative', '<=', 2^32-1});
    options.Mode = validatestring(options.Mode, {'grouped', 'chronological', 'stratifiedOutcomeGroup'});
    options.OutcomeFallback = validatestring(options.OutcomeFallback, {'blocked', 'grouped'});
    T = datareader.trialManifest(manifest);
    T = sortrows(T(T.selected_for_neural, :), 'sample_id');
    assert(~isempty(T) && numel(unique(T.animal_id+"/"+T.session_id)) == 1, ...
        'embedding:RegistrySession', 'Split one nonempty session at a time.');
    if strcmp(options.Mode, 'stratifiedOutcomeGroup')
        T = datareader.mergeOverlapGroups(T);
    end
    G = datareader.auditProvenance(T);
    gate = "neural_cv";
    if strcmp(options.Mode, 'chronological')
        gate = "chronological_cv";
    end
    z = G.analysis == gate;
    status = G.provenance_status(z);
    reason = G.reason(z);
    registry = struct('schemaVersion', 1, 'manifest', T, 'options', options, 'outerFoldId', [], ...
        'innerFoldId', {{}}, 'selectionFoldId', [], 'outerFolds', 0, 'innerFolds', [], ...
        'groups', strings(height(T), 1), 'folds', table(), 'status', status, 'reason', reason, ...
        'foldReductionReason', "", 'conditionDiversity', numel(unique(T.trial_outcome)) > 1);
    if status == "blocked" || (status ~= "validated" && ~options.AllowProvisional) || ...
        (strcmp(options.Mode, 'chronological') && status ~= "validated")
        registry.status = "blocked";
        registry.registryHash = performance.hash(registry, FieldOrder="asGiven");
        return;
    end
    % Connected components of physical identity and overlap membership. Stable
    % keys, rather than saved array positions, determine the component labels.
    n = height(T);
    parent = 1:n;
    for j = 1:n
        linked = find(T.original_trial_id == T.original_trial_id(j) | T.trial_group_id == T.trial_group_id(j));
        for k = linked'
            a = root(parent, j);
            b = root(parent, k);
            parent(b) = a;
        end
    end
    for j = 1:n
        parent(j) = root(parent, j);
    end
    group = strings(n, 1);
    for a = unique(parent)
        ix = parent == a;
        group(ix) = T.sample_id(find(ix, 1));
    end
    registry.groups = group;
    [outer, K] = assign(T, group, options.OuterFolds, options.Seed, options);
    if K == 0
        registry.status = "blocked";
        registry.reason = "INSUFFICIENT_GROUP_OR_OUTCOME_SUPPORT";
        registry.registryHash = performance.hash(registry, FieldOrder="asGiven");
        return;
    end
    registry.outerFoldId = outer;
    registry.outerFolds = K;
    if K < options.OuterFolds
        registry.foldReductionReason = "Outer K reduced for independent-group support";
    end
    registry.innerFoldId = cell(K, 1);
    registry.innerFolds = zeros(K, 1);
    tables = {roles(T, group, outer, 0, "outer", options.Seed)};
    for f = 1:K
        train = outer ~= f;
        [inner, k] = assign(T(train, :), group(train), options.InnerFolds, options.Seed+f, options);
        full = zeros(n, 1);
        full(train) = inner;
        registry.innerFoldId{f} = full;
        registry.innerFolds(f) = k;
        if k > 0, tables{end+1} = roles(T(train, :), group(train), inner, f, "inner", options.Seed+f); end  %#ok<AGROW>
        if k < options.InnerFolds
            registry.foldReductionReason = registry.foldReductionReason+";Inner K reduced/unsupported in outer "+f;
        end
    end
    [registry.selectionFoldId, registry.selectionFolds] = assign(T, group, options.InnerFolds, ...
        options.Seed, options);
    if registry.selectionFolds > 0
        tables{end+1} = roles(T, group, registry.selectionFoldId, 0, "selection", options.Seed);
    end
    registry.folds = vertcat(tables{:});
    registry.outcomeAudit = outcomeAudit(registry);
    registry.outcomeFallbackReason = "";
    registry.validationMode = string(options.Mode);
    if strcmp(options.Mode, 'stratifiedOutcomeGroup')
        if ~registry.conditionDiversity
            registry.validationMode = "singleCondition";
        elseif any(~registry.outcomeAudit.hasBothOutcomes)
            registry.validationMode = "groupedFallback";
            registry.outcomeFallbackReason = "Mixed-outcome coverage infeasible in at least one partition; explicit grouped fallback";
        end
    end
    registry.registryHash = performance.hash(registry, FieldOrder="asGiven");
end
function [id, K] = assign(T, groups, requested, seed, o)
    if strcmp(o.Mode, 'stratifiedOutcomeGroup')
        [id, K] = outcomeFolds(T, groups, requested, seed, o);
        return;
    end
    [keys, ~, g] = unique(groups);
    ng = numel(keys);
    K = min(requested, floor(ng/o.MinTestGroups));
    id = zeros(height(T), 1);
    while K >= 2
        stream = RandStream('mt19937ar', 'Seed', seed);
        fold = zeros(ng, 1);
        if strcmp(o.Mode, 'chronological')
            ix = zeros(ng, 1);
            for j = 1:ng
                ix(j) = min(T.acquisition_index(g == j));
            end
            [~, order] = sort(ix);
            fold(order) = min(K, ceil((1:ng)'*K/ng));
        else
            labels = unique(T.trial_outcome);
            hist = zeros(ng, numel(labels));
            for j = 1:ng
                % Duplicate windows do not increase independent outcome support.
                [~, p] = unique(T.original_trial_id(g == j));
                z = find(g == j);
                z = z(p);
                for l = 1:numel(labels)
                    hist(j, l) = sum(T.trial_outcome(z) == labels(l));
                end
            end
            if ~o.Stratify
                hist = ones(ng, 1);
            end
            total = sum(hist, 1);
            target = max(total/K, 1);
            counts = zeros(K, size(hist, 2));
            sizes = zeros(K, 1);
            jitter = rand(stream, ng, 1);
            [~, order] = sortrows([-sum(hist, 2), jitter], [1 2]);
            for j = order'
                candidates = find(sizes == 0);
                if isempty(candidates)
                    candidates = (1:K)';
                end
                loss = inf(K, 1);
                for f = candidates'
                    trial = counts;
                    trial(f, :) = trial(f, :)+hist(j, :);
                    loss(f) = sum((trial./target).^2, 'all')+sum((sizes+double((1:K)' == f)).^2)/(ng+1)^2;
                end
                % Randomize equal-cost fold labels using a local stream only.
                best = find(abs(loss-min(loss)) < 1e-12);
                f = best(randi(stream, numel(best)));
                fold(j) = f;
                counts(f, :) = counts(f, :)+hist(j, :);
                sizes(f) = sizes(f)+1;
            end
        end
        sizes = accumarray(fold, 1, [K 1]);
        if all(sizes >= o.MinTestGroups & ng-sizes >= o.MinTrainGroups)
            id = fold(g);
            return;
        end
        K = K-1;
    end
    K = 0;
end
function out = roles(T, groups, id, parent, level, seed)
    rows = cell(max(id), 1);
    for f = 1:max(id)
        rows{f} = T(:, {'animal_id', 'session_id', 'phase', 'sample_id', 'original_trial_id', 'trial_outcome'});
        rows{f}.trial_group_id = groups;
        rows{f}.parent_outer_fold = repmat(parent, height(T), 1);
        rows{f}.split_level = repmat(level, height(T), 1);
        rows{f}.fold_id = repmat(f, height(T), 1);
        role = repmat("train", height(T), 1);
        role(id == f) = "test";
        rows{f}.role = role;
        rows{f}.seed = repmat(seed, height(T), 1);
    end
    out = vertcat(rows{:});
end
function r = root(parent, r)
    while parent(r) ~= r
        r = parent(r);
    end
end

function audit = outcomeAudit(registry)
% outcomeAudit Count physical trials, rather than duplicated windows, per role.
    F = registry.folds;
    [g, audit] = findgroups(F(:, {'parent_outer_fold', 'split_level', 'fold_id', 'role'}));
    audit.nSuccess = zeros(height(audit), 1);
    audit.nFailure = zeros(height(audit), 1);
    audit.nGroups = zeros(height(audit), 1);
    for j = 1:height(audit)
        Q = F(g == j, :);
        [~, ix] = unique(Q.original_trial_id);
        audit.nSuccess(j) = sum(Q.trial_outcome(ix) == "Success");
        audit.nFailure(j) = sum(Q.trial_outcome(ix) == "Failure");
        audit.nGroups(j) = numel(unique(Q.trial_group_id));
    end
    audit.successFraction = audit.nSuccess./(audit.nSuccess+audit.nFailure);
    audit.hasBothOutcomes = audit.nSuccess > 0 & audit.nFailure > 0;
end

function [id, K] = outcomeFolds(T, groups, requested, seed, options)
% outcomeFolds Allocate independent groups with explicit outcome coverage.
%   Success/Failure describe attempted reaches. Single-condition CV is valid
%   but distinct. Mixed sessions with fewer than two minority groups are
%   unsupported unless OutcomeFallback explicitly permits grouped CV.
    labels = unique(T.trial_outcome);
    assert(all(ismember(labels, ["Success", "Failure"])), ...
        'embedding:Outcome', 'Outcome CV requires known attempted-reach outcomes.');
    [keys, ~, g] = unique(groups);
    ng = numel(keys);
    present = false(ng, numel(labels));
    for j = 1:ng
        present(j, :) = ismember(labels, T.trial_outcome(g == j));
    end
    K = min(requested, floor(ng/options.MinTestGroups));
    mixed = numel(labels) == 2;
    if mixed
        K = min(K, min(sum(present, 1)));
    end
    id = zeros(height(T), 1);
    stream = RandStream('mt19937ar', 'Seed', seed);
    while K >= 2
        % Mixed groups seed both outcomes; each pure class then fills gaps.
        fold = zeros(ng, 1);
        sizes = zeros(K, 1);
        coverage = zeros(K, numel(labels));
        order = find(sum(present, 2) == numel(labels));
        order = order(randperm(stream, numel(order)));
        remaining = setdiff((1:ng)', order, 'stable');
        remaining = remaining(randperm(stream, numel(remaining)));
        order = [order; remaining];
        for j = order'
            deficit = sum(coverage(:, present(j, :)) == 0, 2);
            candidates = find(deficit == max(deficit));
            candidates = candidates(sizes(candidates) == min(sizes(candidates)));
            f = candidates(randi(stream, numel(candidates)));
            fold(j) = f;
            sizes(f) = sizes(f)+1;
            coverage(f, :) = coverage(f, :)+present(j, :);
        end
        if all(sizes >= options.MinTestGroups & ng-sizes >= options.MinTrainGroups) && ...
                all(coverage > 0, 'all') && all(sum(present, 1)-coverage > 0, 'all')
            id = fold(g);
            return;
        end
        K = K-1;
    end
    K = 0;
    if strcmp(options.OutcomeFallback, 'grouped')
        K = min(requested, floor(ng/options.MinTestGroups));
        while K >= 2
            fold = zeros(ng, 1);
            fold(randperm(stream, ng)) = mod((0:ng-1)', K)+1;
            sizes = accumarray(fold, 1, [K 1]);
            if all(sizes >= options.MinTestGroups & ng-sizes >= options.MinTrainGroups)
                id = fold(g);
                return;
            end
            K = K-1;
        end
        K = 0;
    end
end
