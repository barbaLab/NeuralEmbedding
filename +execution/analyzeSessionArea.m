function [record, errorInfo] = analyzeSessionArea(s, area, cfg, jobMeta)
% ANALYZESESSIONAREA Fit and validate one normalized session-area population.
%   [record,errorInfo] = execution.analyzeSessionArea(session,area,cfg,jobMeta)
%   runs whole-trial nested CV, PR, surrogate PA, full-data tuning and final
%   PCA/FA/GPFA refits with the established R03 formulas and seed attribution.
%
%   JOBMETA.SessionIndex retains cfg.seed + j from the original coordinator.
%   The execution caller decides cfg.useParallel; a cohort worker sets it
%   false. Optional cfg.performance selects explicitly validated numerical
%   candidates. Unit/trial matching has already occurred before this call.
%
%   RECORD preserves animal, session, phase, area, models, validation,
%   parallelAnalysis, participationRatio and error. ERRORINFO independently
%   records the exception identifier/message/stack for the execution sidecar.
%   Per-model convergence failures remain in each fitRecord.error.
%
%   See also execution.planJobs, execution.runOne, embedding.crossValidate.
    j = jobMeta.SessionIndex;
    errorInfo = struct('identifier', '', 'message', '', 'stack', []);
    token = performance.recordStage('sessionArea');  %#ok<NASGU>
    record = struct('animal', s.animal, 'session', s.session, ...
        'phase', s.phase, 'area', area, ...
        'models', struct(), 'validation', [], 'parallelAnalysis', [], ...
        'participationRatio', NaN, 'error', '');

    try
        u = s.area == area;
        if strcmpi(area, 'All')
            u = true(size(u));
        end

        assert(any(u), 'embedding:Area', 'No units for requested area.');

        D = cellfun(@(x) x(u, :), s.counts, 'UniformOutput', false);

        p = cfg.fitOptions;
        p.binWidthMs = cfg.binWidthMs;
        p.unitIds = s.unitIds(u);

        opt = struct('outerFolds', cfg.outerFolds, ...
            'innerFolds', cfg.innerFolds, 'seed', cfg.seed + j, ...
            'foldMode', cfg.foldMode, 'groupIds', s.groupIds, ...
            'fitOptions', p, 'useParallel', cfg.useParallel);

        if isfield(cfg, 'performance') && ~isempty(fieldnames(cfg.performance))
            opt.performance = cfg.performance;
        end

        % Outer folds estimate neural prediction after training-only rank selection.
        record.validation = embedding.crossValidate(D, cfg.methods, cfg.dimensions, opt);

        % PR and surrogate spectra summarize transformed observations separately from CV.
        raw = cellfun(@double, D, 'UniformOutput', false);
        if strcmp(p.transform, 'sqrt')
            raw = cellfun(@sqrt, raw, 'UniformOutput', false);
        end

        pr = diagnostics.options('participationRatio');
        pr.standardize = p.standardize;
        record.participationRatio = diagnostics.ParticipationRatio(raw, pr);

        pa = diagnostics.options('parallelAnalysis');
        pa.nShuffle = cfg.nShuffle;
        pa.seed = cfg.seed + j;
        pa.null = cfg.null;
        pa.standardize = p.standardize;
        pa.useParallel = cfg.useParallel;

        if isfield(s, 'conditions')
            pa.conditions = s.conditions;
        end

        if strcmpi(cfg.null, 'trialShuffle')
            assert(isfield(s, 'conditions'), ...
                'embedding:Conditions', ...
                'trialShuffle requires explicit conditions; use one common label only for homogeneous trial population.');
        end

        record.parallelAnalysis = diagnostics.ParallelAnalysis(raw, pa);

        % Full-data fits support descriptive trajectories; outer scores remain the validation result.
        for method = string(cfg.methods)
            selection = embedding.selectDimension(D, method, cfg.dimensions, opt);
            fitRecord = struct('selection', selection, 'model', [], ...
                'inference', [], 'error', '');

            try
                assert(isfinite(selection.dimension), ...
                    'embedding:Selection', 'No validated dimension for final fit.');

                fp = p;
                fp.dimension = selection.dimension;
                fp.seed = cfg.seed + j;
                if method ~= 'PCA'
                    fp.smoothWidthMs = 0;
                end

                numericalOptions = struct();
                if isfield(cfg, 'performance')
                    numericalOptions = cfg.performance;
                end
                [fitRecord.model, fitRecord.inference] = embedding.fit(D, method, fp, numericalOptions);

                if ~fitRecord.model.fitDiagnostics.converged
                    fitRecord.error = 'Final refit did not converge; do not use for downstream metrics.';
                end
            catch ex
                fitRecord.error = ex.message;
            end

            record.models.(method) = fitRecord;
        end

    catch ex
        record.error = ex.message;
        errorInfo = struct("identifier", ex.identifier, "message", ex.message, "stack", ex.stack);
    end

end
