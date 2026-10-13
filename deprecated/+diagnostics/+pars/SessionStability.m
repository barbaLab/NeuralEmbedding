function pars = SessionStability()
%SESSIONSTABILITY Default parameters for diagnostics.SessionStability.
    pars.ref_session     = 1;     % index of reference session
    pars.d               = 6;     % latent dimension for decoding transfer
    pars.kfold           = 5;
    pars.nPerm           = 1000;
    pars.seed            = 1;
    pars.scale           = true;
end
