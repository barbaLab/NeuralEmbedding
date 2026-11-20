function plan = validationEnvironment(release, root, folders, facts)
% VALIDATIONENVIRONMENT Reuse compatible environments or plan an isolated one.
%   FACTS contains Python probe structs, or [] for unavailable interpreters.
%   This planner performs no installation, Python loading or filesystem writes.
    policy = installation.compatiblePython(release);
    assert(numel(folders) == numel(facts), 'validation:Environment', 'Candidate/probe count differs.');
    reasons = strings(numel(folders), 1);
    for ii = 1:numel(folders)
        if isempty(facts{ii})
            reasons(ii) = "Python unavailable";
            continue;
        end
        [valid, reasons(ii)] = installation.validPython(facts{ii}, policy);
        if valid
            plan = struct('environment', string(folders(ii)), 'reuse', true, ...
                'policy', policy, 'python', facts{ii}, 'reasons', reasons);
            return;
        end
    end
    plan = struct('environment', fullfile(root, '.neuralembedding', 'validation', "matlab-"+policy.release), ...
        'reuse', false, 'policy', policy, 'python', struct(), 'reasons', reasons);
end
