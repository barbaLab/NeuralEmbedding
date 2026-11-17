function output = gpfa_backends(method, device)
% GPFA_BACKENDS Minimal count-based fit using the normal NE projection API.
%   gpfa_backends('GPFA_FREQUENCY') needs no Python installation.
%   gpfa_backends('GPFA_MGPLVM','cuda') needs configured pyenv and CUDA PyTorch.
    if nargin < 1
        method = 'GPFA_FREQUENCY';
    end
    if nargin < 2
        device = 'cpu';
    end
    stream = RandStream('mt19937ar', 'Seed', 912);
    time = (0:99)*.02;
    C = randn(stream, 16, 3)*3;
    counts = cell(5, 1);
    for ii = 1:5
        z = [sin(3*time+.1*ii); cos(5*time+.2*ii); sin(8*time+.3*ii)];
        counts{ii} = round(50+C*z+.5*randn(stream, 16, 100));
    end
    p = embedding.options(struct('dimension', 3, 'binWidthMs', 20, ...
        'transform', 'none', 'maxIterations', 500, 'seed', 17, ...
        'gpfaBackend', struct('device', device)));
    [model, result] = embedding.fit(counts, method, p);
    output = struct('model', model, 'result', result, 'counts', {counts}, 'timeSeconds', time);
    disp(model.fitDiagnostics);
end

