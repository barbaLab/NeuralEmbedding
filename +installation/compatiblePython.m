function policy = compatiblePython(release)
% COMPATIBLEPYTHON Intersect documented MATLAB support with the pinned stack.
    dependencies = installation.manifest();
    release = erase(string(release), "R");
    index = find(dependencies.releases == release, 1);
    assert(~isempty(index), 'installation:Release', ...
        'Supported MATLAB releases are R2024a through R2026b. Found R%s.', release);
    supported = dependencies.pythonCompatibility{index};
    policy = struct('release', release, 'matlabVersions', supported, ...
        'versions', intersect(dependencies.backendPython, supported, 'stable'), ...
        'source', dependencies.compatibilitySource, 'checked', dependencies.compatibilityChecked);
end
