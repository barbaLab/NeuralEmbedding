function Xs = neuronShuffle(X)
%NEURONSHUFFLE Independently permute each column of X.
%   Preserves marginal distribution of each neuron but destroys
%   all cross-neuron and time-structure correlations.
%
%   Input:  X  - [T x N] matrix.
%   Output: Xs - [T x N] shuffled matrix.

[T, N] = size(X);
Xs = X;
for j = 1:N
    Xs(:,j) = X(randperm(T), j);
end
end
