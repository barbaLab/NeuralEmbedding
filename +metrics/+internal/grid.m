function [w,mask,dt] = grid(tr,p)
t=tr.timeSeconds;
assert(numel(t)>=2,'metrics:Insufficient','A physical-time grid needs at least two samples.');
dt=median(diff(t));
assert(all(abs(diff(t)-dt)<=1e-8*max(dt,eps)),'metrics:Unsupported','Irregular sampling requires an explicitly implemented quadrature/derivative estimator.');
mask=t>=p.Window(1) & t<=p.Window(2);
w=dt*ones(size(t));
end
