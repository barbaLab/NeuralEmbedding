function [model, result] = fit(D, method, p, numericalOptions)
% FIT Training-only PCA, FA or GPFA model from binned count trials.
%   model = embedding.fit(counts,method,fitOptions) accepts a numeric array
%   or cells of neurons-by-time count matrices; unequal trial lengths are
%   supported by PCA, FA, GPFA and GPFA_BLOCKINV. GPFA_MGPLVM and
%   GPFA_FREQUENCY require equal lengths; see embedding.methods.
%   [model,result] = embedding.fit(...) also infers the supplied training
%   trials. RESULT follows embedding.infer's latent/prediction contract.
%
%   FITOPTIONS is validated by embedding.options. It defines bin width,
%   count transform, training-only unit filtering/scaling, dimension,
%   initialization seeds and convergence budgets. FA/GPFA require unsmoothed
%   counts. RNG state is restored after independent seeded restarts.
%
%   An optional fourth scalar struct selects numerical implementations:
%     embedding.fit(counts,'GPFA',p,struct('GPFASolver','cholesky'))
%   Reference solvers remain the default. The selected non-reference GPFA
%   solver is recorded in model.params.notes.posteriorSolver.
%
%   MODEL retains schemaVersion=2, matched-unit identities, masks, training
%   statistics, native parameters, orthogonal loadings and convergence
%   diagnostics. PCA's spectrum always describes the full training spectrum.
%   A returned unconverged fit is diagnostic and must not enter final metrics.
%
%   See also embedding.options, embedding.infer, embedding.crossValidate,
%   embedding.internal.prepareFold, performance.backends.
    token = performance.recordStage('embedding.fit');  %#ok<NASGU>

    if nargin < 3
        p = struct();
    end
    if nargin < 4
        numericalOptions = struct();
    end

    p = embedding.options(p);
    D = datareader.trials(D);

    method = upper(validatestring(method, embedding.methods()));

    prepared = embedding.internal.prepareFold(D, method, p);

    if nargout > 1

        [model, result] = embedding.internal.fitPrepared(prepared, method, p, numericalOptions);

    else

        model = embedding.internal.fitPrepared(prepared, method, p, numericalOptions);

    end

end
