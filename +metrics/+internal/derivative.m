function [V,valid,Z] = derivative(tr,p)
[~,~,dt]=metrics.internal.grid(tr,p); Z=tr.Z; available=tr.valid;
if p.AdditionalSmoothingSeconds>0
    sigma=p.AdditionalSmoothingSeconds/dt; x=(-ceil(3*sigma):ceil(3*sigma))';
    h=exp(-.5*(x/sigma).^2); h=h/sum(h);
    starts=find(diff([false;available])==1); stops=find(diff([available;false])==-1);
    for k=1:numel(starts)
        ix=starts(k):stops(k); Z(ix,:)=conv2(Z(ix,:),h,'same')./conv(ones(numel(ix),1),h,'same');
    end
end
V=nan(size(Z)); valid=false(size(available));
ix=(2:size(Z,1)-1)'; good=available(ix-1)&available(ix)&available(ix+1); ix=ix(good);
V(ix,:)=(Z(ix+1,:)-Z(ix-1,:))/(2*dt); valid(ix)=true;
end
