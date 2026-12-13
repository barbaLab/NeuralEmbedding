function [view, selection] = ensembleControl(view, mode, seed)
% ENSEMBLECONTROL Explicit joint unit-count and training-scale sensitivities.
%   Natural retains native units. equalCount samples the smallest QC-eligible
%   area count from EACH area without using activity or test targets; areas
%   are visited in sorted order, so a seed gives one selection. Repetition
%   is controlled by caller-supplied seeds. trainingAreaBalance retains units
%   and requests training-only inverse block-RMS scaling in taskReliability.
%   None of these controls establishes coupling or longitudinal matching.
    if nargin < 3
        seed = 1;
    end
    mode = validatestring(mode, {'natural', 'equalCount', 'trainingAreaBalance'});
    U = datareader.unitManifest(view.unitManifest);
    keep = true(height(U), 1);
    areas = unique(U.area(U.qc_valid));
    if ~strcmp(mode, 'natural')
        assert(numel(areas) >= 2, 'metrics:JointControl', ...
            'Joint controls require QC-eligible units in at least two areas.');
    end
    if strcmp(mode, 'equalCount')
        stream = RandStream('mt19937ar', 'Seed', seed);
        keep(:) = false;
        n = min(arrayfun(@(a)sum(U.area == a & U.qc_valid), areas));
        for area = areas'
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
