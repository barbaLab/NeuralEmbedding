function out = subset(in, ix)
% SUBSET Select trials and keep optional raw-count/observation cells aligned.
    out = in;
    out.trials = in.trials(ix);
    for f = ["rawCounts", "observations"]
        if isfield(in, f)
            out.(f) = in.(f)(ix);
        end
    end
end
