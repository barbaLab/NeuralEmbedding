function out = crossSessionAlignment(Xref, Y, pars)
%CROSSSESSIONALIGNMENT Core computation for diagnostics.CrossSessionAlignment.

assert(size(Xref,1)==size(Y,1) && size(Xref,2)==size(Y,2), ...
    'crossSessionAlignment:dimMismatch', ...
    'Xref and Y must have matching size.');

mx  = mean(Xref,1);  my = mean(Y,1);
X0  = Xref - mx;     Y0 = Y - my;
nx  = norm(X0,'fro'); ny = norm(Y0,'fro');
Xn  = X0 / max(nx, eps);
Yn  = Y0 / max(ny, eps);

[U,~,V] = svd(Yn' * Xn, 'econ');
R       = U * V';

if pars.scale
    sc = nx / max(ny, eps);
else
    sc = 1;
end
Yalign = sc * Y0 * R + mx;
disp_  = norm(Xref - Yalign,'fro')^2 / numel(Xref);

[Qa,~] = qr(X0, 0);
[Qb,~] = qr(Y0, 0);
sv     = svd(Qa' * Qb);
sv     = min(max(sv,-1),1);
angles = acosd(sv);

out                  = struct();
out.Z_aligned        = Yalign;
out.rotation         = R;
out.scale            = sc;
out.disparity        = disp_;
out.principal_angles = angles(:);
out.mean_angle_deg   = mean(angles);
end
