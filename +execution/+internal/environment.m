function env = environment()
% environment MATLAB release and platform; hashes are comparable only within one.
    env = struct('release', string(version('-release')), 'platform', string(computer));
end
