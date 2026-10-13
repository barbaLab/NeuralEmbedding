function D = trials(D)
%TRIALS Validate and normalize binned spike count trials.
%
%   DESCRIPTION
%       Validate that input is a cell array of 2-D numeric matrices with
%       consistent neuron count and at least two time bins. Convert to
%       full double cell array. Enforce that values are non-negative
%       integers (binned spike counts).
%
%   INPUTS:
%       D — cell array of trials, or a 2-D/3-D numeric matrix
%
%   OUTPUTS:
%       D — validated cell array of trials (nUnits x nBins), one per trial
%
%   VALIDATION:
%       - All trials must have the same number of neurons (rows).
%       - Each trial must have at least 2 time bins (columns).
%       - Values must be non-negative integers (spike counts, not rates).
%       - Values must be finite.
%
%   USAGE:
%       D = trials(D);

    % --- Accept numeric input (wrap into cell) ---
    if isnumeric(D)
        if ismatrix(D)
            D = {D};
        else
            D = squeeze(num2cell(D, [1 2]));
        end
    end

    assert(iscell(D) && ~isempty(D), ...
        'embedding:Trials', 'Provide nonempty trial cells.');

    D = D(:);
    n = size(D{1}, 1);

    assert(n > 0, 'embedding:Units', 'No neurons supplied.');

    for k = 1:numel(D)
        validateattributes(D{k}, {'numeric'}, ...
            {'2d', 'real', 'finite', 'nonnegative', 'nonempty'});

        assert(size(D{k}, 1) == n && size(D{k}, 2) >= 2, ...
            'embedding:TrialSize', ...
            'All trials require the same neurons and at least two time bins.');

        assert(all(abs(nonzeros(D{k}) - round(nonzeros(D{k}))) < 1e-9), ...
            'embedding:Counts', ...
            'Input must contain binned spike counts, not rates or z-scores.');

        D{k} = full(double(D{k}));
    end
end
