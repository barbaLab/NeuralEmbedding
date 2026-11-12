function report = summarizeEmbeddingValidation(input, varargin)
% SUMMARIZEEMBEDDINGVALIDATION Normalize saved nested-CV and final-fit records.
%   REPORT = reporting.summarizeEmbeddingValidation(CV) reads a full
%   embedding.crossValidate result. INPUT may instead be an execution
%   record, complete run, NeuralEmbedding object/array, or saved report.
%   Name-value metadata: Animal, Session, Phase, Area, RunID.
%
%   Outer folds are technical evaluations, not independent animals. Inner
%   tuning losses and failed high-rank candidates are retained separately.
%   This function never calls a fitting, inference or CV routine.
    if isstruct(input) && isscalar(input) && isfield(input, 'schemaVersion') && ...
            isfield(input, 'outerFolds') && isfield(input, 'metadata')
        report = input;
        return;
    end
    p = inputParser;
    for f = ["Animal", "Session", "Phase", "Area", "RunID"]
        p.addParameter(char(f), "unknown");
    end
    p.parse(varargin{:});
    base = struct('animal', string(p.Results.Animal), 'session', string(p.Results.Session), ...
        'phase', string(p.Results.Phase), 'area', string(p.Results.Area), ...
        'runID', string(p.Results.RunID), 'provenance', "unknown");
    outer = cell(0, 1);
    inner = cell(0, 1);
    final = cell(0, 1);
    audit = cell(0, 1);

    if isa(input, 'NeuralEmbedding')
        for ii = 1:numel(input)
            ne = input(ii);
            entries = ne.ValidationResults;
            for jj = 1:numel(entries)
                e = entries{jj};
                m = base;
                m.animal = string(e.animal);
                m.session = string(e.session);
                m.area = string(e.area);
                m.provenance = string(e.provenanceStatus);
                m.runID = string(e.sourceID);
                if m.runID == "unknown"
                    m.runID = "cv:"+performance.hash(e.validation);
                end
                if isfield(ne.Meta, 'Phase')
                    m.phase = string(ne.Meta.Phase);
                end
                if e.status == "stale"
                    audit{end+1, 1} = issue(m, "staleCV", "Stored validation belongs to previous preprocessing"); %#ok<AGROW>
                    continue;
                end
                collectCV(e.validation, m);
            end
            % Report only publicly selected model views. Never change a
            % caller's area/condition masks as a side effect of reporting.
            models = ne.Model;
            selectedAreas = ne.ModelAreas;
            for j = 1:numel(models)
                if ~isempty(models{j})
                    m = base;
                    m.animal = string(ne.Animal);
                    m.session = string(ne.Session);
                    m.area = selectedAreas(j);
                    if isfield(ne.Meta, 'Phase')
                        m.phase = string(ne.Meta.Phase);
                    end
                    final{end+1, 1} = finalRow(models{j}, m, NaN); %#ok<AGROW>
                end
            end
        end
    elseif isstruct(input) && isfield(input, 'results')
        if isfield(input, 'execution') && isfield(input.execution, 'manifest')
            base.runID = string(input.execution.manifest.runId);
        end
        for kk = 1:numel(input.results)
            r = input.results{kk};
            if isempty(r) || ~isstruct(r)
                continue;
            end
            collectRecord(r, base);
        end
        % The flat export is a consistency check, not a source for
        % unavailable inner candidate records.
        if isfield(input, 'validation') && istable(input.validation) && ...
                ~isempty(input.validation)
            exported = input.validation;
            if ~isempty(outer)
                reconstructed = vertcat(outer{:});
                for qq = 1:height(exported)
                    row = exported(qq, :);
                    match = reconstructed.animal == string(row.animal) & ...
                        reconstructed.session == string(row.session) & ...
                        reconstructed.area == string(row.area) & ...
                        reconstructed.method == string(row.method) & ...
                        reconstructed.outerFold == row.fold;
                    if sum(match) ~= 1
                        audit{end+1, 1} = issue(base, "runTableMissingFold", ...
                            "Exported validation row has no unique full record"); %#ok<AGROW>
                    else
                        raw = reconstructed(find(match, 1), :);
                        if ~isequaln(raw.mse, row.mse) || ...
                                ~isequaln(raw.r2Constant, row.r2Constant) || ...
                                ~isequaln(raw.r2Event, row.r2Event)
                            audit{end+1, 1} = issue(base, "runTableMismatch", ...
                                "Exported flat score differs from full record"); %#ok<AGROW>
                        end
                    end
                end
                if height(exported) ~= height(reconstructed)
                    audit{end+1, 1} = issue(base, "runTableRowCount", ...
                        "Flat summary and full record differ in row count");
                end
            end
        end
        if isfield(input, 'inputCaveats') && ~isempty(input.inputCaveats)
            for caveat = string(input.inputCaveats(:))'
                audit{end+1, 1} = issue(base, "inputCaveat", caveat); %#ok<AGROW>
            end
        end
        if isfield(input, 'execution') && isfield(input.execution, 'integrity') && ...
                istable(input.execution.integrity)
            jobs = input.execution.integrity;
            unavailable = ~jobs.Verified | jobs.Status ~= "complete";
            for qq = find(unavailable(:))'
                audit{end+1, 1} = issue(base, "job:" + string(jobs.Status(qq)), ... %#ok<AGROW>
                    string(jobs.JobID(qq)) + ": " + string(jobs.Reason(qq)));
            end
        end
        if isfield(input, 'execution') && isfield(input.execution, 'status') && ...
                ~strcmpi(string(input.execution.status), 'complete')
            audit{end+1, 1} = issue(base, "partialExecution", ...
                "Execution completed with missing or invalid jobs");
        end
    elseif isstruct(input) && isfield(input, 'validation') && ...
            isstruct(input.validation) && isfield(input.validation, 'summary') && ...
            isfield(input, 'area')
        collectRecord(input, base);
    elseif isstruct(input) && isfield(input, 'summary') && isfield(input, 'folds')
        collectCV(input, base);
    else
        error('reporting:Input', ...
            'Use a complete CV, execution record, run, NeuralEmbedding object or normalized report.');
    end

    report = struct();
    report.schemaVersion = 1;
    report.outerFolds = joinRows(outer);
    report.innerCandidates = joinRows(inner);
    report.finalFits = joinRows(final);
    report.integrity = joinRows(audit);
    if ~isempty(report.outerFolds)
        T = report.outerFolds;
        keys = T.animal + "|" + T.session + "|" + T.area + "|" + T.method + ...
            "|" + string(T.outerFold) + "|" + T.runID;
        assert(numel(unique(keys)) == height(T), 'reporting:DuplicateFold', ...
            'Duplicate animal/session/area/method/outer-fold keys.');
    end
    report.sessionSummaries = summarizeSessions(report.outerFolds);
    report.groupSummaries = summarizeAnimals(report.sessionSummaries);
    report.figureSource = struct();
    spaces = "unknown";
    definitions = "unknown";
    if ~isempty(report.outerFolds)
        spaces = unique(report.outerFolds.scoreSpace, 'stable');
        definitions = unique(report.outerFolds.scoreDefinition, 'stable');
    end
    report.metadata = struct('schemaVersion', 1, 'generatedUTC', ...
        string(datetime('now', 'TimeZone', 'UTC')), 'inputType', string(class(input)), ...
        'scoreDefinition', definitions, 'scoreSpace', spaces, ...
        'independentBiologicalUnit', "animal (not folds, units or trials)", ...
        'provenanceGate', "Unverified dependence groups prohibit leakage-safe claims", ...
        'scientificallyValidated', false, ...
        'limitation', "Reports summarize frozen predictive records, not causal or animal-level inference");

    function collectRecord(rec, inherited)
        m = inherited;
        for field = ["animal", "session", "phase", "area"]
            if isfield(rec, field)
                m.(field) = string(rec.(field));
            end
        end
        if isfield(rec, 'validation') && ~isempty(rec.validation) && ...
                isfield(rec.validation, 'summary')
            collectCV(rec.validation, m);
        else
            audit{end+1, 1} = issue(m, "missingCV", "No complete validation structure");
        end
        if isfield(rec, 'models') && isstruct(rec.models)
            names = fieldnames(rec.models);
            for nameIdx = 1:numel(names)
                fr = rec.models.(names{nameIdx});
                if ~isstruct(fr) || ~isfield(fr, 'model') || isempty(fr.model)
                    audit{end+1, 1} = issue(m, "missingFinalFit", "No final model: " + string(names{nameIdx})); %#ok<AGROW>
                else
                    dim = NaN;
                    if isfield(fr, 'selection') && isfield(fr.selection, 'dimension')
                        dim = fr.selection.dimension;
                    end
                    final{end+1, 1} = finalRow(fr.model, m, dim); %#ok<AGROW>
                end
            end
        end
        if isfield(rec, 'error') && strlength(string(rec.error)) > 0
            audit{end+1, 1} = issue(m, "recordError", string(rec.error));
        end
    end

    function collectCV(cv, m)
        assert(istable(cv.summary) && iscell(cv.folds) && ...
            height(cv.summary) == numel(cv.folds), 'reporting:CVSchema', ...
            'CV summary and fold records disagree.');
        required = {'method', 'fold', 'dimension', 'mse', 'r2Constant', 'r2Event', ...
            'nUnits', 'converged', 'error'};
        assert(all(ismember(required, cv.summary.Properties.VariableNames)), ...
            'reporting:CVSchema', 'Outer-fold table lacks required fields.');
        if isfield(cv, 'provenanceStatus')
            m.provenance = string(cv.provenanceStatus);
        end
        scoreSpace = "transformed-count space; see options.fitOptions";
        scoreDefinition = "1 - held-out model SSE / training-only baseline SSE";
        if isfield(cv, 'scoreSpace')
            scoreSpace = string(cv.scoreSpace);
            scoreDefinition = string(cv.scoreDefinition);
        end
        assert(isscalar(scoreSpace) && isscalar(scoreDefinition), ...
            'reporting:ScoreSpace', 'Each CV record must declare one score space and definition.');
        for ff = 1:height(cv.summary)
            s = cv.summary(ff, :);
            fold = cv.folds{ff};
            assert(string(fold.method) == string(s.method) && fold.fold == s.fold, ...
                'reporting:CVSchema', 'Outer summary and nested-fold identities disagree.');
            nTrain = NaN; nTest = NaN; gTrain = NaN; gTest = NaN;
            if isfield(cv, 'outerFoldId') && ~isempty(cv.outerFoldId)
                split = cv.outerFoldId(:);
                nTrain = sum(split ~= s.fold);
                nTest = sum(split == s.fold);
                if isfield(cv, 'options') && isfield(cv.options, 'groupIds') && ...
                        ~isempty(cv.options.groupIds)
                    group = string(cv.options.groupIds(:));
                    assert(numel(group) == numel(split), 'reporting:GroupIDs', ...
                        'CV dependence-group count and trial count disagree.');
                    gTrain = numel(unique(group(split ~= s.fold)));
                    gTest = numel(unique(group(split == s.fold)));
                end
            end
            status = "valid";
            if strlength(string(s.error)) > 0
                status = "failed";
            elseif ~logical(s.converged)
                status = "nonconverged";
            elseif ~all(isfinite([s.mse, s.r2Constant, s.r2Event]))
                status = "partial";
            end
            row = table(m.animal, m.session, m.phase, m.area, m.runID, ...
                string(s.method), double(s.fold), double(s.dimension), ...
                double(s.mse), double(s.r2Constant), double(s.r2Event), ...
                double(s.nUnits), logical(s.converged), string(s.error), status, ...
                m.provenance, nTrain, nTest, gTrain, gTest, ...
                'VariableNames', {'animal', 'session', 'phase', 'area', 'runID', ...
                'method', 'outerFold', 'dimension', 'mse', 'r2Constant', ...
                'r2Event', 'nUnits', 'converged', 'error', 'status', ...
                'provenanceStatus', 'nTrainTrials', 'nTestTrials', ...
                'nTrainGroups', 'nTestGroups'});
            row.scoreSpace = scoreSpace;
            row.scoreDefinition = scoreDefinition;
            outer{end+1, 1} = row; %#ok<AGROW>
            if isfield(fold, 'innerScores') && ~isempty(fold.innerScores)
                L = fold.innerScores;
                assert(isfield(cv, 'candidateDimensions') && ...
                    size(L, 1) == numel(cv.candidateDimensions), ...
                    'reporting:InnerSchema', 'Candidate rank count differs from loss matrix rows.');
                for rankIdx = 1:size(L, 1)
                    for gg = 1:size(L, 2)
                        errorText = "";
                        if isfield(fold, 'innerErrors') && ~isempty(fold.innerErrors)
                            assert(isequal(size(fold.innerErrors), size(L)), ...
                                'reporting:InnerSchema', 'Inner errors and losses differ in shape.');
                            % Candidates that fit leave an empty cell, not a message.
                            if ~isempty(fold.innerErrors{rankIdx, gg})
                                errorText = string(fold.innerErrors{rankIdx, gg});
                            end
                        end
                        cStatus = "finite";
                        if ~isfinite(L(rankIdx, gg))
                            cStatus = "unknown";
                            if strlength(errorText) > 0
                                cStatus = "failed";
                            end
                        end
                        inner{end+1, 1} = table(m.animal, m.session, m.phase, m.area, ... %#ok<AGROW>
                            m.runID, string(s.method), double(s.fold), ...
                            double(cv.candidateDimensions(rankIdx)), double(gg), ...
                            double(L(rankIdx, gg)), isfinite(L(rankIdx, gg)), ...
                            errorText, cStatus, ...
                            'VariableNames', {'animal', 'session', 'phase', 'area', ...
                            'runID', 'method', 'outerFold', 'dimension', ...
                            'innerFold', 'mse', 'finite', 'error', 'status'});
                    end
                end
            end
        end
    end
end

function t = joinRows(rows)
    if isempty(rows)
        t = table();
    else
        t = vertcat(rows{:});
    end
end

function t = finalRow(model, m, selected)
    converged = false;
    if isfield(model, 'fitDiagnostics') && isfield(model.fitDiagnostics, 'converged')
        converged = logical(model.fitDiagnostics.converged);
    end
    t = table(m.animal, m.session, m.phase, m.area, m.runID, ...
        string(model.method), double(model.options.dimension), double(selected), ...
        converged, "fullDataDescriptive", ...
        'VariableNames', {'animal', 'session', 'phase', 'area', 'runID', ...
        'method', 'dimension', 'selectedDimension', 'converged', 'role'});
end

function t = issue(m, code, description)
    t = table(m.animal, m.session, m.phase, m.area, m.runID, ...
        string(code), string(description), 'VariableNames', ...
        {'animal', 'session', 'phase', 'area', 'runID', 'code', 'description'});
end

function t = summarizeSessions(folds)
    t = table();
    if isempty(folds)
        return;
    end
    keys = unique(folds.animal + "|" + folds.session + "|" + ...
        folds.area + "|" + folds.method + "|" + folds.runID, 'stable');
    rows = cell(numel(keys), 1);
    for ii = 1:numel(keys)
        keep = folds.animal + "|" + folds.session + "|" + folds.area + ...
            "|" + folds.method + "|" + folds.runID == keys(ii);
        f = folds(keep, :);
        valid = f.status == "valid";
        a = NaN; b = NaN;
        if any(valid)
            a = mean(f.r2Constant(valid));
            b = mean(f.r2Event(valid));
        end
        status = "valid";
        if ~all(valid)
            status = "partial";
        end
        if ~any(valid)
            status = "failed";
        end
        rows{ii} = table(f.animal(1), f.session(1), f.phase(1), f.area(1), ...
            f.method(1), f.runID(1), a, b, height(f), sum(valid), status, ...
            'VariableNames', {'animal', 'session', 'phase', 'area', 'method', ...
            'runID', 'r2Constant', 'r2Event', 'nRequested', 'nValid', 'status'});
    end
    t = vertcat(rows{:});
end

function t = summarizeAnimals(sessions)
    t = table();
    if isempty(sessions)
        return;
    end
    known = ~ismissing(sessions.animal) & strlength(strtrim(sessions.animal)) > 0 & ...
        sessions.animal ~= "unknown";
    sessions = sessions(known, :);
    if isempty(sessions)
        return;
    end
    keys = unique(sessions.animal + "|" + sessions.phase + "|" + ...
        sessions.area + "|" + sessions.method + "|" + sessions.runID, 'stable');
    rows = cell(numel(keys), 1);
    for ii = 1:numel(keys)
        keep = sessions.animal + "|" + sessions.phase + "|" + sessions.area + ...
            "|" + sessions.method + "|" + sessions.runID == keys(ii);
        s = sessions(keep, :);
        ok = s.nValid > 0;
        a = NaN; b = NaN;
        if any(ok)
            a = mean(s.r2Constant(ok));
            b = mean(s.r2Event(ok));
        end
        rows{ii} = table(s.animal(1), s.phase(1), s.area(1), s.method(1), ...
            s.runID(1), a, b, height(s), sum(ok), ...
            'VariableNames', {'animal', 'phase', 'area', 'method', ...
            'runID', 'r2Constant', 'r2Event', 'nSessions', 'nValidSessions'});
    end
    t = vertcat(rows{:});
end
