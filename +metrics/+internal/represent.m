function [train, test, model] = represent(in, trainIDs, testIDs, p, causal)
    train = metrics.internal.subset(in, trainIDs);
    test = metrics.internal.subset(in, testIDs);
    model = [];
    if strcmp(p.EvaluationScope, 'conditionalOnSuppliedEmbedding')
        assert(~causal, 'metrics:Unsupported', ...
            'Causal forecasting requires raw counts and fullyCrossValidated prefix inference.');
        return;
    end
    assert(strcmp(p.EvaluationScope, 'fullyCrossValidated'), 'metrics:Options', 'Unknown evaluation scope.');
    assert(isfield(in, 'rawCounts'), 'metrics:Unsupported', ...
        'Fully cross-validated representation fitting requires raw counts.');
    assert(all(arrayfun(@(x)all(x.valid), in.trials)), 'metrics:Unsupported', ...
        'This count backend does not support missing observation bins.');
    assert(numel(unique(string({in.trials.AnimalID}))) == 1 && numel(unique(string({in.trials.SessionID}))) == 1, ...
        'metrics:Unsupported', 'Refitted neural representations currently support one animal/session at a time.');
    [~, ~, dt] = metrics.internal.grid(in.trials(1), p);
    fp = p.FitOptions;
    fp.dimension = p.Dimension;
    fp.binWidthMs = dt*1000;
    fp.unitIds = in.unitIDs;
    fp.seed = p.Seed;
    if ~strcmpi(p.Method, 'PCA')
        fp.smoothWidthMs = 0;
    end
    model = embedding.fit(train.rawCounts, p.Method, fp);
    acceptance = embedding.fitAcceptance(model);
    assert(acceptance.accepted, 'metrics:Insufficient', 'Fold fit rejected: %s.', acceptance.reason);
    train = apply(train, model, causal);
    test = apply(test, model, causal);
end
function out = apply(out, model, causal)
    if causal
        z = embedding.inferCausal(model, out.rawCounts, out.unitIDs);
    else
        z = embedding.infer(model, out.rawCounts, [], out.unitIDs);
    end
    for j = 1:numel(out.trials)
        out.trials(j).Z = z.latent{j}';
        if causal
            out.trials(j).valid = out.trials(j).valid & z.valid{j};
        end
    end
    out.model = model;
end
