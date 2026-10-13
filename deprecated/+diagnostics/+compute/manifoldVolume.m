function out = manifoldVolume(Z, pars)
%MANIFOLDVOLUME Core computation for diagnostics.ManifoldVolume.

C  = cov(Z, 1);
ev = real(eig(C));
ev = max(ev, pars.regularise);

out        = struct();
out.logdet = sum(log(ev));
out.pcavol = prod(sqrt(max(ev, 0)));
out.pr     = sum(ev)^2 / max(sum(ev.^2), eps);  % participation ratio

switch lower(pars.method)
    case 'convhull'
        d = size(Z,2);
        if d > 2
            warning('manifestVolume:convhull', ...
                'Convex hull requested for d=%d; projecting to first 2 dims.', d);
            Z2 = Z(:,1:2);
        else
            Z2 = Z;
        end
        try
            [~, vol] = convhull(Z2(:,1), Z2(:,2));
            out.convhull_vol = vol;
        catch ME
            warning('manifoldVolume:convhullFail', ...
                'convhull failed: %s', ME.message);
            out.convhull_vol = NaN;
        end
    case 'logdet'
        % already computed above
    case 'pcavol'
        % already computed above
    otherwise
        error('manifoldVolume:unknownMethod', ...
            'Unknown method ''%s''. Use ''logdet'', ''pcavol'', or ''convhull''.', ...
            pars.method);
end
end
