function yperm = labelPermute(labels, stratified)
%LABELPERMUTE Permute labels, optionally stratified by class.
%   Stratified permutation permutes within each class independently
%   (equivalent to exchanging which trials belong to each class while
%   keeping class sizes identical). Use for balanced designs.
%
%   Input:
%       labels      - [T x 1] numeric labels.
%       stratified  - logical (default false). If true, permute within class.
%
%   Output:
%       yperm - [T x 1] permuted labels.

if nargin < 2, stratified = false; end
labels = labels(:);
if ~stratified
    yperm = labels(randperm(numel(labels)));
    return;
end
% Within-class permutation (preserves class sizes).
yperm   = labels;
classes = unique(labels);
for c   = 1:numel(classes)
    idx         = find(labels == classes(c));
    yperm(idx)  = labels(idx(randperm(numel(idx))));
end
end
