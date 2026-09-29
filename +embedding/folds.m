function id = folds(n, k, seed, mode, groups)
%FOLDS Whole trial groups stay together. Blocked folds respect trial order.
if nargin<5 || isempty(groups), groups=(1:n)'; end
assert(numel(groups)==n,'embedding:Groups','One group ID is required per trial.');
[~,~,g]=unique(groups(:),'stable'); ng=max(g);
assert(k>=2 && k<=ng && k==fix(k),'embedding:Folds','Need at least k independent trial groups.');
switch lower(mode)
    case 'random'
        stream=RandStream('mt19937ar','Seed',seed); order=randperm(stream,ng);
        fold=zeros(ng,1); fold(order)=mod(0:ng-1,k)+1;
    case 'blocked'
        fold=min(k,ceil((1:ng)'*k/ng));
    otherwise
        error('embedding:Folds','foldMode must be random or blocked.');
end
id=fold(g);
end
