function sub = frequencyObservedState(state, obs)
% FREQUENCYOBSERVEDSTATE Restrict a fitted frequency model to observed units.
%   Loading, offset and noise posteriors keep their fitted values; only the
%   unit rows are selected, so no parameter is refit. OBS is a logical mask
%   over the model's retained units.
    assert(islogical(obs) && numel(obs) == state.yDims && any(obs), 'embedding:Mask', ...
        'The observed-unit mask must select retained units of the fitted model.');
    sub = state;
    sub.yDims = nnz(obs);
    sub.d.mean = state.d.mean(obs);
    sub.d.cov = state.d.cov(obs);
    sub.phi.b = state.phi.b(obs);
    sub.phi.mean = state.phi.mean(obs);
    sub.C.means = {state.C.means{1}(obs, :)};
    sub.C.covs = {state.C.covs{1}(obs)};
    sub.C.moments = {state.C.moments{1}(obs)};
end
