function [valid, reason] = validPython(info, policy, architecture)
% VALIDPYTHON Reject unsupported versions, Store aliases and incompatible ABIs.
    if nargin < 3, architecture = string(computer('arch')); end
    machines = struct('win64', ["amd64", "x86_64"], ...
        'glnxa64', ["amd64", "x86_64"], 'maci64', ["amd64", "x86_64"], ...
        'maca64', ["arm64", "aarch64"]);
    valid = false;
    reason = "";
    if ~ismember(string(info.minor), policy.versions)
        reason = "Python "+info.minor+" is not supported by this MATLAB release and the pinned GPFA stack.";
    elseif ~strcmp(info.implementation, 'CPython') || info.bits ~= 64 || info.freeThreaded
        reason = "A standard 64-bit CPython build is required.";
    elseif info.microsoftStore
        reason = "Microsoft Store Python is not supported by the MATLAB Python interface.";
    elseif ~isfield(machines, architecture) || ~ismember(string(info.machine), machines.(architecture))
        reason = "Python and MATLAB architectures do not match.";
    else
        valid = true;
    end
end
