function agreement = loadingAgreement(a, b)
% LOADINGAGREEMENT Principal-angle agreement of two models' loading subspaces.
%   AGREEMENT = embedding.loadingAgreement(A, B) compares the column spaces
%   of the scale-restored loadings of A and B on the units both retained.
%   A and B are fitted models or lightweight structs with fields unitIds,
%   scale and C (as stored in CV fold records). Loadings are mapped back to
%   transformed-count units (scale .* C) before comparison, so models with
%   different training standardization are compared in the same space.
%
%   AGREEMENT fields:
%     meanCos2   mean squared cosine of the principal angles (1 = identical
%                subspaces); invariant to rotation and scaling of latents
%     minCos2    smallest squared cosine (the worst-aligned direction)
%     rank       number of compared directions (smaller of the two ranks)
%     nCommon    units retained by both models
%     chance     expected meanCos2 for random subspaces, rank/nCommon
%   NaN values mean fewer common units than compared directions.
%
%   See also embedding.cvGate, embedding.fitWithQuality.
    [ua, sa, Ca] = parts(a);
    [ub, sb, Cb] = parts(b);
    [common, ia, ib] = intersect(ua, ub, 'stable');
    rank = min(size(Ca, 2), size(Cb, 2));
    agreement = struct('meanCos2', NaN, 'minCos2', NaN, 'rank', rank, ...
        'nCommon', numel(common), 'chance', rank/max(numel(common), 1));
    if numel(common) <= rank
        return;
    end
    qa = orth(sa(ia).*Ca(ia, :));
    qb = orth(sb(ib).*Cb(ib, :));
    if size(qa, 2) < rank || size(qb, 2) < rank
        return;
    end
    cosines = svd(qa'*qb);
    cosines = min(cosines(1:rank), 1);
    agreement.meanCos2 = mean(cosines.^2);
    agreement.minCos2 = min(cosines.^2);
end

function [ids, scale, C] = parts(model)
% parts Retained unit IDs, training scales and native loadings.
    assert(isstruct(model) && isscalar(model) && isfield(model, 'unitIds'), ...
        'embedding:LoadingAgreement', 'Each input needs unitIds and loadings.');
    ids = string(model.unitIds(:));
    if isfield(model, 'C')
        C = double(model.C);
    elseif isfield(model, 'params') && isfield(model.params, 'C')
        C = double(model.params.C);
    elseif isfield(model, 'loadings')
        C = double(model.loadings);
    else
        error('embedding:LoadingAgreement', 'No loadings found.');
    end
    scale = ones(size(C, 1), 1);
    if isfield(model, 'scale') && numel(model.scale) == size(C, 1)
        scale = double(model.scale(:));
    end
    assert(numel(ids) == size(C, 1), 'embedding:LoadingAgreement', ...
        'Unit IDs and loading rows differ in number.');
end
