function ll = frequencyPluginScore(model, Y, obs)
% FREQUENCYPLUGINSCORE Exact classical-GPFA marginal log likelihood at the
%   frequency model's posterior-mean parameters.
%   Y holds prepared trials (retained units x bins); OBS selects the retained
%   units that enter the likelihood. Loading uncertainty and the circular-GP
%   approximation of the fitted model are ignored, so this is a plug-in score,
%   not the frequency model's variational bound.
    state = model.backendState;
    assert(islogical(obs) && numel(obs) == size(Y{1}, 1) && any(obs), 'embedding:Mask', ...
        'The observed-unit mask must select retained units.');
    pars = struct('C', state.C.means{1}(obs, :), 'd', state.d.mean(obs), ...
        'R', diag(1./state.phi.mean(obs)), 'covType', 'rbf', ...
        'gamma', state.gamma, 'eps', state.eps, ...
        'notes', struct('RforceDiagonal', true));
    observed = cellfun(@(y)y(obs, :), Y, 'UniformOutput', false);
    [~, ll] = embedding.GPFA.core_gpfa.exactInferenceWithLL( ...
        embedding.internal.sequence(observed), pars, 'getLL', true);
end
