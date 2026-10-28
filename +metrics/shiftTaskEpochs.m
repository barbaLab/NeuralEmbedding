function [shifted, manifest] = shiftTaskEpochs(in, seed)
% SHIFTTASKEPOCHS Trialwise circular label-shift surrogate, retaining counts.
% Not a biological permutation test. A vacuous label shift is rejected.
    shifted = metrics.internal.validateInput(in);
    s = RandStream('Threefry', 'Seed', seed);
    manifest = metrics.internal.idTable(in, (1:numel(in.trials))');
    manifest.ShiftBins = zeros(height(manifest), 1);
    for j = 1:numel(in.trials)
        labels = in.trials(j).TaskEpoch;
        n = numel(labels);
        assert(n > 1 && numel(unique(labels)) > 1, 'metrics:VacuousNull', ...
            'Labels cannot be changed by a circular shift.');
        offsets = randperm(s, n-1);
        found = false;
        for offset = offsets
            candidate = circshift(labels, offset);
            if any(candidate ~= labels)
                found = true;
                break;
            end
        end
        assert(found, 'metrics:VacuousNull', 'Every candidate shift left labels unchanged.');
        shifted.trials(j).TaskEpoch = candidate;
        manifest.ShiftBins(j) = offset;
    end
end
