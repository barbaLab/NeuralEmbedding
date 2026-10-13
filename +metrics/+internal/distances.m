function D = distances(A,B)
%DISTANCES Exact block pairwise squared distances; no 3-D pair tensor.
D=zeros(size(A,1),size(B,1));
for d=1:size(A,2), D=D+(A(:,d)-B(:,d)').^2; end
assert(all(isfinite(D),'all'),'metrics:Numerical','Pairwise distance overflow.');
end
