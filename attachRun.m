function [NE, attached] = attachRun(NE, run)
% attachRun Attach cohort validation to matching session objects explicitly.
%   [NE, attached] = attachRun(NE, run) verifies every available CV record
%   before changing any object. Animal/session keys, ordered units/trials/
%   groups, bin width, counts and physical times must match exactly.
%   Subset or cropped runs require reconstruction from their selected source
%   sessions; they cannot be labelled as validation of a full-session object.
%
%   Each object gains its jobs' execution.record structs (addRecords, with
%   origin "run:<runId>") and the validation of each cv record. All records
%   of a job share the cv record's population, which is the one checked.
%   Descriptive models and display masks are preserved. Reattaching the same
%   run is idempotent. Jobs without a cv record remain in the returned
%   attachment audit as unavailable.
%   For frozen descriptive models use NeuralEmbedding.fromSessionFit.
    assert(isa(NE, 'NeuralEmbedding') && ~isempty(NE), ...
        'NeuralEmbedding:Population', 'Supply a nonempty NeuralEmbedding array.');
    assert(isstruct(run) && isscalar(run) && all(isfield(run, {'results', 'jobs'})) && iscell(run.results) && ...
        isfield(run, 'execution') && isfield(run.execution, 'manifest'), ...
        'NeuralEmbedding:Run', 'Supply a complete validateNE run with its execution manifest.');
    animals = strings(numel(NE), 1);
    sessions = animals;
    for ii = 1:numel(NE)
        animals(ii) = string(NE(ii).Animal);
        sessions(ii) = string(NE(ii).Session);
    end
    keys = table(animals, sessions);
    assert(height(unique(keys)) == numel(NE), ...
        'NeuralEmbedding:SessionIdentity', 'Object animal/session keys must be unique.');
    sourceID = string(run.execution.manifest.runId);
    pending = cell(0, 1);
    audit = cell(height(run.jobs), 1);
    for ii = 1:height(run.jobs)
        job = run.jobs(ii, :);
        records = run.results{job.SessionIndex, job.AreaIndex};
        assert(iscell(records), 'NeuralEmbedding:Run', 'Malformed session/area record list.');
        rec = execution.internal.jobView(records, job);
        index = find(animals == string(rec.animal) & sessions == string(rec.session));
        assert(isscalar(index), 'NeuralEmbedding:SessionIdentity', ...
            'Run record %s/%s has no unique source object.', rec.animal, rec.session);
        area = string(rec.area);
        if strcmpi(area, 'All')
            area = "AllNeurons";
        end
        state = "unavailable";
        if isstruct(rec.validation) && isfield(rec.validation, 'summary')
            assert(isfield(rec.validation, 'population'), ...
                'NeuralEmbedding:Population', 'This run lacks a verified count/time population signature.');
            NE(index).attachValidation(rec.validation, area, ...
                'SourceID', sourceID, 'CheckOnly', true);
            state = "attached";
        end
        if ~isempty(records)
            pending{end+1, 1} = struct('index', index, 'area', area, 'cv', rec.validation, ...
                'records', {records}); %#ok<AGROW>
        end
        audit{ii} = table(string(rec.animal), string(rec.session), area, state, ...
            'VariableNames', {'animal', 'session', 'area', 'status'});
    end
    % Commit only after all count, time and identity checks have passed.
    for ii = 1:numel(pending)
        item = pending{ii};
        if isstruct(item.cv)
            NE(item.index).attachValidation(item.cv, item.area, 'SourceID', sourceID);
        end
        records = item.records;
        for k = 1:numel(records)
            records{k}.origin = "run:"+sourceID;  % the id does not depend on origin
        end
        NE(item.index).addRecords(records);
    end
    attached = vertcat(audit{:});
end
