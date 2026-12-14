function view = jobView(records, job)
% jobView One job's records as one struct: validation, models and diagnostics.
%   VIEW = jobView(RECORDS, JOB) reads the cell of execution.record structs
%   a validateNE job produced (run.results{s,a}) together with its row of
%   run.jobs (Animal, Session, Phase, Area, Error). VIEW has the fields
%   animal, session, phase, area, validation ([] without a cv record),
%   models (one field per model record, its payload), parallelAnalysis,
%   participationRatio and error. Readers that summarize whole jobs use it.
    view = struct('animal', string(job.Animal), 'session', string(job.Session), ...
        'phase', string(job.Phase), 'area', string(job.Area), 'validation', [], ...
        'models', struct(), 'parallelAnalysis', [], 'participationRatio', NaN, ...
        'error', string(job.Error));
    for k = 1:numel(records)
        r = records{k};
        switch r.kind
            case "cv"
                view.validation = r.payload;
            case "model"
                view.models.(r.options.method) = r.payload;
            case "metric"
                if isfield(r.options, 'metric') && r.options.metric == "countDiagnostics"
                    view.participationRatio = r.payload.participationRatio;
                    view.parallelAnalysis = r.payload.parallelAnalysis;
                end
        end
    end
end
