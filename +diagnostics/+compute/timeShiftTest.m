function out = timeShiftTest(X, labels, pars)
%TIMESHIFTTEST Core computation for diagnostics.TimeShiftTest.
%   Circular time-shift preserves within-neuron autocorrelation; suitable
%   for peri-event spike-rate arrays aligned to a grasping event.

rng(pars.seed);
T       = size(X,1);
foldId  = makeFolds(T, pars.kfold, labels);
obsAcc  = centroidDecode(X, labels, pars.d, foldId);
nullAcc = zeros(pars.nPerm,1);

for p = 1:pars.nPerm
    Xs = X;
    for j = 1:size(X,2)
        Xs(:,j) = circshift(X(:,j), randi(T-1));
    end
    nullAcc(p) = centroidDecode(Xs, labels, pars.d, foldId);
end

pval = (1 + sum(nullAcc >= obsAcc)) / (pars.nPerm + 1);
z    = (obsAcc - mean(nullAcc)) / max(std(nullAcc), eps);

out               = struct();
out.obs_accuracy  = obsAcc;
out.null_accuracy = nullAcc;
out.pvalue        = pval;
out.effect_z      = z;
end

% ── helpers (duplicated from permutationTest for package independence) ──
function acc = centroidDecode(X, labels, d, foldId)
labels  = labels(:);
classes = unique(labels);
k       = max(foldId);
pred    = zeros(size(labels));
for f = 1:k
    te  = foldId == f;
    tr  = ~te;
    Xtr = X(tr,:);  Xte = X(te,:);
    ytr = labels(tr);
    mu  = mean(Xtr,1);
    [~,~,V] = svd(Xtr - mu, 'econ');
    W   = V(:, 1:min(d, size(V,2)));
    Ztr = (Xtr - mu) * W;
    Zte = (Xte - mu) * W;
    cent= zeros(numel(classes), size(Ztr,2));
    for c = 1:numel(classes)
        cent(c,:) = mean(Ztr(ytr == classes(c),:), 1);
    end
    for i = 1:size(Zte,1)
        [~,ix] = min(sum((cent - Zte(i,:)).^2, 2));
        pred(te) = classes(ix);
    end
end
acc = mean(pred == labels);
end

function foldId = makeFolds(T, k, labels)
foldId  = zeros(T,1);
classes = unique(labels);
for c   = 1:numel(classes)
    idx = find(labels == classes(c));
    idx = idx(randperm(numel(idx)));
    for i = 1:numel(idx)
        foldId(idx(i)) = mod(i-1,k)+1;
    end
end
end
