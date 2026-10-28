function [view, selection] = ensembleControl(view, mode, seed)
% ENSEMBLECONTROL Explicit joint unit-count and training-scale sensitivities.
%   Natural retains native units. equalCount samples the smaller QC-eligible
%   count from EACH area without using activity or test targets. Repetition
%   is controlled by caller-supplied seeds. trainingAreaBalance retains units
%   and requests training-only inverse block-RMS scaling in taskReliability.
%   None of these controls establishes coupling or longitudinal matching.
    if nargin < 3
        seed = 1;
    end
    mode = validatestring(mode, {'natural', 'equalCount', 'trainingAreaBalance'});
    U = datareader.unitManifest(view.unitManifest);
    keep = true(height(U), 1);
    if ~strcmp(mode, 'natural')
        assert(string(view.ensembleView) == "RFA_S1_JOINT" && ...
            any(U.area == "RFA" & U.qc_valid) && any(U.area == "S1" & U.qc_valid), ...
            'metrics:JointControl', 'Joint controls require both native areas.');
    end
    if strcmp(mode, 'equalCount')
        stream = RandStream('mt19937ar', 'Seed', seed);
        keep(:) = false;
        n = min(sum(U.area == "RFA" & U.qc_valid), sum(U.area == "S1" & U.qc_valid));
        for area = ["RFA", "S1"]
            ix = find(U.area == area & U.qc_valid);
            % Stable identities make seeded sampling independent of input row order.
            [~, order] = sort(U.compound_unit_id(ix));
            ix = ix(order);
            keep(ix(randperm(stream, numel(ix), n))) = true;
        end
    end
    selection = U;
    selection.selected = keep;
    selection.control_id = repmat(string(mode), height(U), 1);
    selection.selection_seed = repmat(seed, height(U), 1);
    view.unitManifest = U(keep, :);
    view.counts = cellfun(@(x)x(keep, :), view.counts, 'UniformOutput', false);
    view.controlId = string(mode);
    view.controlSeed = seed;
    view.analysisNormalization = 'none';
    if strcmp(mode, 'trainingAreaBalance')
        view.analysisNormalization = 'trainingAreaRMS';
    end
end
