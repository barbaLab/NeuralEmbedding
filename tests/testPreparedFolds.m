function tests = testPreparedFolds
    tests = functiontests(localfunctions);
end
function D = fixture()
    s = RandStream('Threefry', 'Seed', 118);
    D = cell(8, 1);
    for k = 1:8
        D{k} = [randi(s, 7, 6, 21);zeros(1, 21)];
    end
end
function testPCAFullSpectrumAndRank(t)
    D = fixture();
    p = embedding.options(struct('standardize', true, 'smoothWidthMs', 30));
    a = embedding.internal.prepareFold(D(1:6), 'PCA', p, struct('trainingIds', 1:6));
    for dim = [1 2 4]
        p.dimension = dim;
        direct = embedding.fit(D(1:6), 'PCA', p);
        cached = embedding.internal.fitPrepared(a, 'PCA', p);
        t.verifyTrue(performance.compareResults(cached, direct).passed);
        t.verifyEqual(a.numericalRank, rank(a.y-mean(a.y, 2)));
    end
    changed = D;
    changed{7} = changed{7}+100000;
    b = embedding.internal.prepareFold(changed(1:6), 'PCA', p, struct('trainingIds', 1:6));
    t.verifyEqual(a.CacheKey, b.CacheKey);
    c = embedding.internal.prepareFold(D(2:7), 'PCA', p, struct('trainingIds', 2:7));
    t.verifyNotEqual(a.CacheKey, c.CacheKey);
    p.standardize = false;
    t.verifyError(@()embedding.internal.fitPrepared(a, 'PCA', p), 'embedding:Preparation');
end
function testFARestartsAndDegenerateRank(t)
    D = fixture();
    p = embedding.options(struct('dimension', 2, 'nStarts', 2));
    a = embedding.internal.prepareFold(D, 'FA', p, struct('trainingIds', 1:8));
    old = rng;
    direct = embedding.fit(D, 'FA', p);
    cached = embedding.internal.fitPrepared(a, 'FA', p);
    t.verifyEqual(rng, old);
    t.verifyTrue(performance.compareResults(cached, direct).passed);
    flat = {repmat(0:19, 5, 1), repmat(20:39, 5, 1)};
    p.transform = 'none';
    p.dimension = 2;
    t.verifyError(@()embedding.fit(flat, 'PCA', p), 'embedding:Rank');
end
