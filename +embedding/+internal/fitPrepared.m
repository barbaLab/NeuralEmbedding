function [model, result] = fitPrepared(prepared, method, p, numericalOptions)
% FITPREPARED Fit a candidate using the same training fold's observations.
%   Seeds and independent FA/GPFA restarts retain the public fit semantics.
%   Only preparation-compatible options may change between candidates.
    if nargin < 4
        numericalOptions = struct();
    end
    numericalOptions = performance.backends(numericalOptions);
    p = embedding.options(p);
    method = upper(validatestring(method, embedding.methods()));
    assert(prepared.schemaVersion == 1 && strcmp(prepared.method, method), 'embedding:Preparation', ...
        'Prepared method differs.');
    model = prepared.model;
    if isempty(p.unitIds)
        p.unitIds = model.inputUnitIds;
    end
    assert(isequaln(embedding.internal.preparationParameters(p), prepared.parameters), ...
        'embedding:Preparation', 'Training preprocessing or unit order differs from the prepared fold.');
    assert(sum(model.unitMask) > p.dimension || (strcmp(method, 'PCA') && sum(model.unitMask) >= p.dimension), ...
        'embedding:Rank', 'Requested dimension exceeds available nonconstant units (FA/GPFA require d<N).');
    assert(prepared.numericalRank >= p.dimension, 'embedding:Rank', ...
        'Training data have insufficient numerical rank.');
    if startsWith(method, 'GPFA_')
        reference = performance.backends();
        assert(strcmp(numericalOptions.GPFASolver, reference.GPFASolver) && ...
            strcmp(numericalOptions.ToeplitzBackend, reference.ToeplitzBackend), 'embedding:BackendOptions', ...
            'Classical numerical solver overrides do not apply to optional GPFA methods.');
        [model, result] = embedding.internal.fitAlternativeGPFA(prepared, method, p);
        return
    end
    model.options = p;
    model.fitTimeUTC = char(datetime('now', 'TimeZone', 'UTC'));
    y = prepared.y;
    Y = prepared.Y;
    old = rng; cleanup = onCleanup(@()rng(old));  %#ok<NASGU>
    rng(p.seed, 'twister');
    token = performance.recordStage('fit prepared candidate');  %#ok<NASGU>
    % Retain the full training spectrum while selecting the requested loading columns.
    if strcmp(method, 'PCA')
        u = prepared.pcaLoadings;
        ev = prepared.spectrum;
        model.loadings = u(:, 1:p.dimension);
        model.orthLoadings = model.loadings;
        model.orthTransform = eye(p.dimension);
        model.spectrum = ev;
        model.cumulativeVariance = cumsum(ev) / sum(ev);
        model.varianceDefinition = 'PCA covariance spectrum of training observations (after specified smoothing)';
        model.fitDiagnostics = struct('converged', true, 'logLikelihood', [], 'restart', 1);
        [model.params, model.ppca] = ppcaParameters(u, ev, size(y, 2), p, model.observationMean);

        % Fit independent starts and prefer convergence before comparing likelihood.
    else
        starts = cell(p.nStarts, 1);
        paramsAll = cell(p.nStarts, 1);
        best = -Inf;
        bestIdx = 0;

        for r = 1:p.nStarts
            rng(p.seed + r - 1, 'twister');
            try
                % Factor Analysis step
                perfFA = performance.recordStage('FA initialization');
                [fa, faLL] = embedding.GPFA.core_twostage.fastfa(y, p.dimension, ...
                    'cyc', p.faMaxIterations, 'tol', p.tolerance, ...
                    'minVarFrac', p.minVarFraction, 'verbose', p.verbose);
                clear perfFA;
                assert(~isempty(fa) && all(isfinite(faLL)), ...
                    'embedding:FAFit', 'FA initialization failed.');

                params = struct('C', fa.L, 'd', fa.d, 'R', diag(fa.Ph));

                % GPFA extension (kernel covariance)
                if strcmp(method, 'GPFA')
                    params.covType = 'rbf';
                    params.gamma = (p.binWidthMs / p.startTauMs)^2 * ones(1, p.dimension);
                    params.eps = p.gpNoise * ones(1, p.dimension);
                    params.notes = struct('learnKernelParams', true, ...
                        'learnGPNoise', false, ...
                        'RforceDiagonal', true);
                    if ~strcmp(numericalOptions.GPFASolver, 'reference')
                        params.notes.posteriorSolver = numericalOptions.GPFASolver;
                    end
                    if ~strcmp(numericalOptions.ToeplitzBackend, 'reference')
                        params.notes.toeplitzBackend = numericalOptions.ToeplitzBackend;
                    end
                    seq = embedding.internal.sequence(Y);
                    perfEM = performance.recordStage('GPFA EM');
                    [params, ~, LL, elapsed] = embedding.GPFA.core_gpfa.em(params, seq, ...
                        'emMaxIters', p.maxIterations, 'tol', p.tolerance, ...
                        'minVarFrac', p.minVarFraction, 'freqLL', 1, 'verbose', p.verbose);
                    clear perfEM;
                    [~, score] = embedding.GPFA.core_gpfa.exactInferenceWithLL(seq, params, 'getLL', true);
                    limit = p.maxIterations;
                else
                    LL = faLL;
                    elapsed = [];
                    limit = p.faMaxIterations;
                    S = params.C * params.C' + params.R;
                    L = chol(S, 'lower');
                    dy = y - params.d;
                    score = -0.5 * (numel(y) * log(2 * pi) + ...
                        size(y, 2) * 2 * sum(log(diag(L))) + ...
                        sum((L \ dy).^2, 'all'));
                end

                % Numerical sanity checks
                assert(isfinite(score) && all(isfinite(params.C), 'all') && all(diag(params.R) > 0), ...
                    'embedding:NumericalFit', 'Nonfinite model or nonpositive observation variance.');

                % Allow only likelihood decreases within the scale-dependent tolerance.
                delta = diff([LL(:); score]);
                monotone = all(delta >= -1e-6 * max(1, max(abs(LL))));

                starts{r} = struct(...
                    'restart', r, ...
                    'logLikelihood', LL, ...
                    'finalLogLikelihood', score, ...
                    'iterationSeconds', elapsed, ...
                    'converged', numel(LL) < limit && monotone, ...
                    'monotoneLikelihood', monotone, ...
                    'error', '');
                paramsAll{r} = params;

                % Track best start (prefer converged over unconverged)
                eligible = bestIdx == 0 || ...
                    (starts{r}.converged && ~starts{bestIdx}.converged) || ...
                    (starts{r}.converged == starts{bestIdx}.converged && score > best);
                if monotone && eligible
                    best = score;
                    bestIdx = r;
                end

            catch ex
                starts{r} = struct(...
                    'restart', r, ...
                    'converged', false, ...
                    'error', getReport(ex, 'extended', 'hyperlinks', 'off'));
            end
        end

        assert(bestIdx > 0, ...
            'embedding:FitFailed', 'All starts failed: %s', ...
            strjoin(cellfun(@(s) s.error, starts, 'UniformOutput', false), ' | '));

        % Orthogonalize loadings and transform
        [~, model.orthLoadings, model.orthTransform] = embedding.GPFA.util.orthogonalize(...
            zeros(p.dimension, 1), paramsAll{bestIdx}.C);

        % Store best model
        model.params = paramsAll{bestIdx};
        model.loadings = model.params.C;
        model.fitDiagnostics = starts{bestIdx};
        model.restartDiagnostics = starts;
        model.restartParameters = paramsAll;

        % This spectrum describes shared observation covariance, not latent-path variance.
        shared = model.loadings * model.loadings';
        model.spectrum = sort(max(real(eig(shared)), 0), 'descend');
        model.cumulativeVariance = cumsum(model.spectrum) / trace(shared+model.params.R);
        model.sharedFraction = trace(shared) / trace(shared+model.params.R);
        model.varianceDefinition = ...
            'Cumulative model-implied shared covariance / total model-implied covariance';
        model.fitDiagnostics.noiseFloorUnits = find(...
            diag(model.params.R) <= p.minVarFraction * var(y, 1, 2) * 1.001);

        if strcmp(method, 'GPFA')
            model.fitDiagnostics.timescaleMs = p.binWidthMs ./ sqrt(model.params.gamma);
        end

        model.logLikelihood = starts{bestIdx}.finalLogLikelihood;
        % Retain the fitted orthogonal transform: C*x == Corth*(T*x).
    end

    % Assemble result
    if nargout > 1
        result = embedding.infer(model, prepared.rawTrials);
    end

end

function [params, ppca] = ppcaParameters(U, spectrum, nBins, p, mu)
% ppcaParameters Probabilistic PCA (Tipping & Bishop 1999) of the PCA subspace.
%   The noise variance is the mean of the discarded maximum-likelihood
%   covariance eigenvalues, floored at minVarFraction of the mean observation
%   variance as FA floors each private variance. W = U_q (L_q - s2 I)^(1/2)
%   keeps the PCA subspace; PCA latents and loadings are unchanged.
    nUnits = size(U, 1);
    q = p.dimension;
    lambda = zeros(nUnits, 1);
    lambda(1:numel(spectrum)) = spectrum*(nBins-1)/nBins;  % spectrum uses 1/(n-1)
    noiseFloor = p.minVarFraction*mean(lambda);
    unfloored = NaN;
    if q < nUnits
        unfloored = mean(lambda(q+1:end));
    end
    s2 = max(unfloored, noiseFloor);  % max ignores NaN when nothing is discarded
    W = U(:, 1:q).*sqrt(max(lambda(1:q)-s2, 0))';
    params = struct('C', W, 'd', mu, 'R', s2*eye(nUnits));
    ppca = struct('noiseVariance', s2, 'unflooredNoiseVariance', unfloored, ...
        'noiseFloor', noiseFloor, 'floored', ~(unfloored >= noiseFloor), ...
        'covarianceNormalization', "maximum likelihood (1/n)", ...
        'definition', "PPCA likelihood of the PCA subspace (Tipping & Bishop 1999)");
end
