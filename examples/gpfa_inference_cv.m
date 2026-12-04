function output = gpfa_inference_cv(method, device)
% GPFA_INFERENCE_CV Held-out inference, scoring, prediction and dimension selection.
%   output = gpfa_inference_cv(method, device) fits one GPFA backend on training
%   trials of synthetic counts, then infers held-out trajectories, scores held-out
%   trials, predicts three held-out units from the others, and selects a latent
%   dimension within the backend by cross-validation.
%
%   gpfa_inference_cv('GPFA_FREQUENCY') needs no Python installation.
%   gpfa_inference_cv('GPFA_MGPLVM', 'cuda') needs configured pyenv and CUDA PyTorch.
%
%   Scores are comparable only within one backend. Inferring latents from every
%   test unit is not a predictive score; the leave-unit-out step is.
    if nargin < 1
        method = 'GPFA_FREQUENCY';
    end
    if nargin < 2
        device = 'cpu';
    end
    stream = RandStream('mt19937ar', 'Seed', 912);
    time = (0:59)*.02;
    nUnits = 20;
    nTrials = 8;
    C = randn(stream, nUnits, 3)*3;
    counts = cell(nTrials, 1);
    for ii = 1:nTrials
        z = [sin(3*time+.4*ii); cos(5*time+.2*ii); sin(8*time+.3*ii)];
        counts{ii} = round(50+C*z+.5*randn(stream, nUnits, numel(time)));
    end
    % bGPFA optimizes a variational objective and needs a larger step budget.
    steps = 200;
    if strcmp(method, 'GPFA_MGPLVM')
        steps = 500;
    end
    fitOptions = struct('dimension', 3, 'binWidthMs', 20, 'transform', 'none', ...
        'maxIterations', steps, 'seed', 17, 'gpfaBackend', struct('device', device));
    p = embedding.options(fitOptions);

    % Split by whole trials, then fit on the training trials only.
    trainIdx = 1:6;
    testIdx = 7:8;
    model = embedding.fit(counts(trainIdx), method, p);

    % Held-out latent trajectories, inferred from all test units with the model frozen.
    inferred = embedding.infer(model, counts(testIdx));

    % Held-out trial score; its name states whether it is exact or approximate.
    score = embedding.scoreTrials(model, counts(testIdx));

    % Leave-unit-out: infer from the other units, then predict units 3, 8 and 12.
    prediction = embedding.predictUnits(model, counts(testIdx), [3 8 12]);

    % Dimension selection within this backend; failed candidates stay visible.
    cvOptions = struct('design', "flat", 'folds', 4, 'seed', 3, 'foldMode', 'random', ...
        'score', "trialScore", 'fitOptions', rmfield(fitOptions, 'dimension'));
    cv = embedding.crossValidate(counts, method, 1:5, cvOptions);

    output = struct('model', model, 'inferred', inferred, 'score', score, ...
        'prediction', prediction, 'cv', cv, 'counts', {counts}, 'timeSeconds', time);
    fprintf('Held-out score (%s): %.3f per observation\n', score.name, score.perObservation);
    fprintf('Leave-unit-out R2 versus the training mean: %.3f\n', prediction.score.r2Constant);
    disp(cv.byDimension);
    fprintf('Selected dimension: %g\n', cv.selectedDimension);
end
