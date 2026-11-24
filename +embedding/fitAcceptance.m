function acceptance = fitAcceptance(model)
% FITACCEPTANCE Fail-closed numerical fit gate, distinct from call completion.
%   Optional GPFA models require the versioned corrected-driver certificate.
%   Historical fixed-budget models must be refit, never relabelled accepted.
%   Explicit supplied trajectories/algebraic models without a fitting record
%   remain usable as descriptive inputs; that is not a certified fitted model.
    acceptance = struct('schemaVersion', 1, 'applicable', false, 'accepted', true, ...
        'reason', "supplied_input_without_a_fitted_model", 'method', "", 'criterion', "none");
    if isempty(model), return; end
    assert(isstruct(model) && isscalar(model), 'embedding:FitAcceptance', 'Expected one value model.');
    fitted = isfield(model, 'fitDiagnostics') || isfield(model, 'schemaVersion') || isfield(model, 'method');
    if ~fitted, return; end
    acceptance.applicable = true;
    acceptance.accepted = false;
    acceptance.reason = "missing_or_unsatisfied_convergence_diagnostics";
    if isfield(model, 'method'), acceptance.method = upper(string(model.method)); end
    if ~isscalar(acceptance.method)
        acceptance.reason = "invalid_method_identity";
        return;
    end
    if ~ismember(acceptance.method, ["PCA", "FA", "GPFA", "GPFA_BLOCKINV", "GPFA_MGPLVM", "GPFA_FREQUENCY"])
        acceptance.reason = "unrecognized_fitted_method";
        return;
    end
    if ~isfield(model, 'fitDiagnostics') || ~isstruct(model.fitDiagnostics) || ...
            ~isscalar(model.fitDiagnostics) || ~isfield(model.fitDiagnostics, 'converged')
        return;
    end
    if ~isequal(model.fitDiagnostics.converged, true)
        acceptance.reason = "optimizer_not_converged";
        if isfield(model.fitDiagnostics, 'status') && isscalar(string(model.fitDiagnostics.status))
            acceptance.reason = acceptance.reason+":"+string(model.fitDiagnostics.status);
        end
        return;
    end
    optional = ismember(acceptance.method, ["GPFA_BLOCKINV", "GPFA_MGPLVM", "GPFA_FREQUENCY"]);
    if optional
        if ~isfield(model.fitDiagnostics, 'convergence')
            acceptance.reason = "missing_corrected_driver_certificate_refit_required";
            return;
        end
        certificate = model.fitDiagnostics.convergence;
        if ~isstruct(certificate) || ~isscalar(certificate) || ...
                ~all(isfield(certificate, {'schemaVersion', 'accepted', 'criterion', 'driver'})) || ...
                ~isequal(certificate.schemaVersion, 1) || ~isequal(certificate.accepted, true)
            acceptance.reason = "missing_or_rejected_driver_certificate";
            return;
        end
        drivers = struct('GPFA_BLOCKINV', "NE-blockinv-em-v1", ...
            'GPFA_MGPLVM', "NE-mgplvm-fit-v1", 'GPFA_FREQUENCY', "NE-frequency-em-v1");
        if ~isscalar(string(certificate.driver)) || string(certificate.driver) ~= drivers.(acceptance.method) || ...
                ~isscalar(string(certificate.criterion)) || strlength(string(certificate.criterion)) == 0
            acceptance.reason = "unknown_convergence_driver_refit_required";
            return;
        end
        acceptance.criterion = string(certificate.criterion);
        if ~isfield(model, 'params') || ~isstruct(model.params) || ~isscalar(model.params) || ...
                ~all(isfield(model.params, {'C','R'})) || isempty(model.params.C) || isempty(model.params.R)
            acceptance.reason = "missing_optional_observation_parameters";
            return;
        end
    else
        acceptance.criterion = "classical_fit_convergence";
    end
    if isfield(model, 'loadings') && (~isreal(model.loadings) || any(~isfinite(model.loadings), 'all'))
        acceptance.reason = "nonfinite_loading_parameters";
        return;
    end
    if isfield(model, 'params')
        if isfield(model.params, 'C') && (~isreal(model.params.C) || any(~isfinite(model.params.C), 'all'))
            acceptance.reason = "nonfinite_loading_parameters";
            return;
        end
        if isfield(model.params, 'R') && ~isempty(model.params.R)
            noise = model.params.R;
            if size(noise,1) ~= size(noise,2) || ~isreal(noise) || any(~isfinite(noise), 'all')
                acceptance.reason = "invalid_observation_noise";
                return;
            end
            [~, status] = chol((noise+noise')/2);
            if status ~= 0
                acceptance.reason = "nonpositive_observation_noise";
                return;
            end
        end
    end
    acceptance.accepted = true;
    acceptance.reason = "accepted_numerical_fit_not_global_optimum_or_biological_validation";
end
