function out = ParallelAnalysis(X, p)
% PARALLELANALYSIS Trial-aware surrogate spectra, not a universal intrinsic rank.
% Observations are neurons x time (numeric or trial cells), transformed
% explicitly upstream. Null options describe different scientific questions.
    scope = performance.recordStage('surrogate spectra');  %#ok<NASGU>
    if nargin < 2
        p = struct();
    end
    p = diagnostics.options('parallelAnalysis', p);
    X = datareader.trials(X, 'continuous');
    n = size(X{1}, 1);
    A = cat(2, X{:});
    mu = mean(A, 2);
    sd = std(A, 1, 2);
    keep = sd > 0;
    assert(any(keep), 'diagnostics:Variance', 'All neurons have zero variance.');
    if ~p.standardize
        sd = ones(n, 1);
    end
    X = cellfun(@(a)(a(keep, :)-mu(keep))./sd(keep), X, 'UniformOutput', false);
    scale = max(abs(cat(2, X{:})), [], 'all');
    X = cellfun(@(a)a/scale, X, 'UniformOutput', false);
    obs = spectrum(X);
    nullEig = zeros(numel(obs), p.nShuffle);
    if isempty(p.conditions)
        p.conditions = ones(numel(X), 1);
    end
    assert(numel(p.conditions) == numel(X), 'diagnostics:Conditions', 'One condition per trial is required.');
    assert(~any(ismissing(string(p.conditions(:))) | strlength(strtrim(string(p.conditions(:)))) == 0), ...
        'diagnostics:Conditions', 'Condition labels must be nonmissing.');
    lengths = cellfun(@(a)size(a, 2), X);
    [~, ~, groups] = unique(string(p.conditions(:))+"_"+string(lengths));
    p.null = validatestring(p.null, {'circularShift', 'trialShuffle', 'independentBins'});
    if strcmp(p.null, 'trialShuffle')
        assert(all(accumarray(groups, 1) >= 2), 'diagnostics:Null', ...
            'trialShuffle requires at least two trials per condition/length group.');
    end
    if p.useParallel
        assert(license('test', 'Distrib_Computing_Toolbox'), 'diagnostics:Parallel', ...
            'Parallel Computing Toolbox unavailable.');
        parfor s = 1:p.nShuffle
            nullEig(:, s) = replicate(X, p, groups, s);
        end
    else
        for s = 1:p.nShuffle
            nullEig(:, s) = replicate(X, p, groups, s);
        end
    end
    thr = prctile(nullEig, p.pct, 2);
    retained = obs > thr;
    % Count only the leading consecutive eigenvalues above their null thresholds.
    first = find(~retained, 1);
    if isempty(first)
        dim = numel(obs);
    else
        dim = first-1;
    end
    out = struct('recommended_dim', dim, 'obs_eig', obs*scale^2, 'null_eig', nullEig*scale^2, ...
        'threshold', thr*scale^2, 'pct_variance', cumsum(obs)/sum(obs), ...
        'unitMask', keep, 'options', p, 'retentionRule', 'Leading consecutive eigenvalues above rank-specific null percentile');
end
function ev = spectrum(X)
    A = cat(2, X{:});
    A = A-mean(A, 2);
    C = (A*A')/size(A, 2);
    ev = sort(max(real(eig((C+C')/2)), 0), 'descend');
end
function ev = replicate(X, p, groups, s)
    stream = RandStream('Threefry', 'Seed', p.seed);
    stream.Substream = s;
    Y = X;
    switch p.null
        case 'circularShift'
            for t = 1:numel(X)
                for j = 1:size(X{t}, 1)
                    Y{t}(j, :) = circshift(X{t}(j, :), randi(stream, size(X{t}, 2))-1);
                end
            end
        case 'trialShuffle'
            for g = unique(groups)'
                ix = find(groups == g);
                for j = 1:size(X{1}, 1)
                    order = ix(randperm(stream, numel(ix)));
                    for t = 1:numel(ix)
                        Y{ix(t)}(j, :) = X{order(t)}(j, :);
                    end
                end
            end
        case 'independentBins'
            for t = 1:numel(X)
                for j = 1:size(X{t}, 1)
                    Y{t}(j, :) = X{t}(j, randperm(stream, size(X{t}, 2)));
                end
            end
    end
    ev = spectrum(Y);
end
