function precomp = makePrecomp(seq,xDim)
%MAKEPRECOMP BLAS covariance accumulation without call-by-reference MEX writes.
Tall=[seq.T]; Tmax=max(Tall); dif=(1:Tmax)'-(1:Tmax); Tu=unique(Tall);
byLength=repmat(struct('nList',[],'T',0,'numTrials',0,'PautoSUM',[]),1,numel(Tu));
precomp=repmat(struct('absDif',abs(dif),'difSq',dif.^2,'Tall',Tall,'Tu',byLength),1,xDim);
for i=1:xDim
    for j=1:numel(Tu)
        T=Tu(j); ix=find(Tall==T);
        X=zeros(numel(ix),T); V=zeros(T);
        for k=1:numel(ix)
            X(k,:)=seq(ix(k)).xsm(i,:);
            V=V+seq(ix(k)).VsmGP(:,:,i);
        end
        precomp(i).Tu(j)=struct('nList',ix,'T',T,'numTrials',numel(ix),'PautoSUM',V+X'*X);
    end
end
end
