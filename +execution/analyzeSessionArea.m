function [record, errorInfo] = analyzeSessionArea(s, area, cfg, jobMeta)
% analyzeSessionArea Run a projection backend on one count population.
%   The scheduler sends value-type session data only. cfg.engine names a
%   callback(counts, cfg, context) returning validation and models. The
%   default execution.countModels preserves the established PCA/FA/GPFA
%   numerical engines; future projections supply another callback.
%
%   Context carries ordered identities, count/time hashes, per-session split
%   options and the frozen job seed. Worker code neither reads nor modifies
%   NeuralEmbedding handles. No figure is created here.
    errorInfo = struct('identifier', '', 'message', '', 'stack', []);
    token = performance.recordStage('sessionArea'); %#ok<NASGU>
    record = struct('animal', s.animal, 'session', s.session, ...
        'phase', s.phase, 'area', area, 'models', struct(), 'validation', [], ...
        'parallelAnalysis', [], 'participationRatio', NaN, 'error', '');
    try
        selected = string(s.area) == string(area);
        if any(strcmpi(string(area), ["All", "AllNeurons"]))
            selected(:) = true;
        end
        assert(any(selected), 'embedding:Area', 'No units for requested area.');
        D = cellfun(@(x)x(selected, :), s.counts, 'UniformOutput', false);
        seed = cfg.seed+jobMeta.SessionIndex;
        if isfield(jobMeta, 'BaseSeed')
            seed = jobMeta.BaseSeed;
        end
        population = extract.signature(s, area);
        context = struct('seed', seed, 'binWidthMs', s.binWidthMs, ...
            'unitIds', s.unitIds(selected), 'trialIds', s.trialIds, ...
            'groupIds', s.groupIds, 'population', population);
        for field = ["cv", "conditions", "provenanceStatus"]
            if isfield(s, field)
                context.(field) = s.(field);
            end
        end
        engine = "execution.countModels";
        if isfield(cfg, 'engine')
            engine = string(cfg.engine);
        end
        result = feval(char(engine), D, cfg, context);
        assert(isstruct(result) && isscalar(result) && ...
            all(isfield(result, {'validation', 'models'})) && ...
            isstruct(result.models) && isscalar(result.models), ...
            'execution:EngineResult', 'The engine must return scalar validation and models structs.');
        cv = result.validation;
        assert(isstruct(cv) && isscalar(cv) && ...
            all(isfield(cv, {'summary', 'folds', 'methods', 'outerFoldId'})) && ...
            istable(cv.summary) && iscell(cv.folds) && ...
            numel(cv.outerFoldId) == numel(D) && height(cv.summary) == numel(cv.folds), ...
            'execution:EngineResult', 'The engine must return full CV records for the supplied trial population.');
        columns = {'method', 'stage', 'fold', 'dimension', 'mse', 'r2Constant', 'r2Event', ...
            'nUnits', 'fitConverged', 'error'};
        assert(all(ismember(columns, cv.summary.Properties.VariableNames)) && ...
            isequal(string(cv.methods(:)), string(cfg.methods(:))), ...
            'execution:EngineResult', 'CV columns or method identities differ from the requested contract.');
        assert(all(isfield(cv, {'scoreSpace', 'scoreDefinition'})), ...
            'execution:EngineResult', 'The backend must declare its score space and baseline definition.');
        foldIds = unique(cv.outerFoldId(:));
        evaluated = cv.summary(cv.summary.stage ~= "inner", :);  % outer-fold performance rows
        assert(isequal(double(foldIds), (1:numel(foldIds))') && numel(foldIds) >= 2 && ...
            height(evaluated) == numel(foldIds)*numel(cfg.methods) && ...
            all(ismember(string(cv.summary.method), string(cfg.methods))) && ...
            all(ismember(evaluated.fold, foldIds)) && ...
            height(unique(evaluated(:, {'method', 'fold'}))) == height(evaluated), ...
            'execution:EngineResult', 'Every requested method/fold must have one complete CV record.');
        for ii = 1:numel(cv.folds)
            fold = cv.folds{ii};
            assert(isstruct(fold) && isscalar(fold) && ...
                all(isfield(fold, {'method', 'fold'})) && ...
                string(fold.method) == string(cv.summary.method(ii)) && fold.fold == cv.summary.fold(ii), ...
                'execution:EngineResult', 'CV detail and summary fold identities differ.');
        end
        if ~isfield(cfg, 'fitFinal') || cfg.fitFinal
            assert(all(isfield(result.models, cellstr(string(cfg.methods)))), ...
                'execution:EngineResult', 'Requested descriptive fits are missing from the backend result.');
        end
        for method = string(fieldnames(result.models))'
            final = result.models.(method);
            assert(isstruct(final) && isscalar(final) && all(isfield(final, {'model', 'error'})) && ...
                (ischar(final.error) || (isstring(final.error) && isscalar(final.error))) && ...
                (~isempty(final.model) || strlength(string(final.error)) > 0), ...
                'execution:EngineResult', 'Each final-fit record needs a model or an explicit error.');
        end
        execution.internal.assertValues(result);
        record.population = population;
        record.engine = engine;
        record.validation = cv;
        record.validation.population = population;
        record.validation.trialIds = string(s.trialIds(:));
        for field = ["models", "parallelAnalysis", "participationRatio"]
            if isfield(result, field)
                record.(field) = result.(field);
            end
        end
        if isfield(s, 'provenanceStatus') && ~isfield(record.validation, 'provenanceStatus')
            record.validation.provenanceStatus = s.provenanceStatus;
        end
        if isfield(result, 'diagnosticError') && ~isempty(result.diagnosticError)
            record.error = result.diagnosticError;
        end
    catch ex
        record.error = ex.message;
        errorInfo = struct('identifier', ex.identifier, 'message', ex.message, 'stack', ex.stack);
    end
end
