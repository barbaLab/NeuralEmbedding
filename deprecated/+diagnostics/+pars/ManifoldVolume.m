function pars = ManifoldVolume()
%MANIFOLDVOLUME Default parameters for diagnostics.ManifoldVolume.
    pars.method     = 'logdet';   % 'logdet' | 'pcavol' | 'convhull'
    pars.regularise = 1e-10;
end
