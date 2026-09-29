function Xs = circularShift(X)
%CIRCULARSHIFT Independently circular-shift each column of X by a random amount.
%   Preserves within-neuron autocorrelation (appropriate for peri-event
%   time series aligned to grasping). Destroys neuron-to-event alignment.
%
%   Input:  X  - [T x N] matrix.
%   Output: Xs - [T x N] shifted matrix.

[T, N] = size(X);
Xs     = X;
for j  = 1:N
    Xs(:,j) = circshift(X(:,j), randi(T-1));
end
end
