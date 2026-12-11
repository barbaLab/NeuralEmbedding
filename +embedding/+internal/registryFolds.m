function [id, K] = registryFolds(registry, trialKeys, parentOuterFold)
% REGISTRYFOLDS Validate and map a shared registry onto supplied trial order.
%   parentOuterFold omitted/-1 gives outer folds; 0 gives full-training
%   rank-selection folds; f>0 gives inner folds restricted to outer train f.
%   Extra/missing keys, tampering and any dependent group crossing fail.
    if nargin < 3
        parentOuterFold = -1;
    end
    assert(isstruct(registry) && isfield(registry, 'registryHash'), ...
        'embedding:Registry', 'Supply a generated split registry.');
    assert(performance.hash(rmfield(registry, 'registryHash'), ...
        FieldOrder="asGiven") == registry.registryHash, ...
        'embedding:RegistryIntegrity', 'The split registry has changed since generation.');
    assert(registry.outerFolds >= 2, 'embedding:Registry', 'No supported grouped CV plan.');
    keys = string(trialKeys(:));
    [ok, ix] = ismember(keys, registry.manifest.sample_id);
    assert(all(ok) && numel(unique(keys)) == numel(keys), 'embedding:RegistryKeys', ...
        'Unmapped/duplicate trial keys.');
    if parentOuterFold < 0
        full = registry.outerFoldId;
        K = registry.outerFolds;
        eligible = true(size(full));
    elseif parentOuterFold == 0
        full = registry.selectionFoldId;
        K = registry.selectionFolds;
        eligible = true(size(full));
    else
        assert(parentOuterFold <= registry.outerFolds, 'embedding:Registry', 'Invalid outer parent.');
        full = registry.innerFoldId{parentOuterFold};
        K = registry.innerFolds(parentOuterFold);
        eligible = registry.outerFoldId ~= parentOuterFold;
    end
    assert(K >= 2, 'embedding:RegistrySupport', 'Insufficient independent training groups for inner CV.');
    assert(numel(ix) == sum(eligible) && all(eligible(ix)), ...
        'embedding:RegistryKeys', 'The evaluation/training key population does not match this split.');
    % Restore the caller's trial order without changing the registered membership.
    id = full(ix);
    groups = registry.groups(ix);
    assert(all(ismember(id, 1:K)) && numel(unique(id)) == K, 'embedding:Registry', 'Invalid fold assignments.');
    for g = unique(groups)'
        assert(numel(unique(id(groups == g))) == 1, 'embedding:RegistryLeakage', ...
            'A dependent group crosses folds.');
    end
end
