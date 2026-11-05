function obj = fromSessionFit(session, fitRecord, varargin)
% FROMSESSIONFIT Restore an interactive object from an audited full-data fit.
%   NE = NeuralEmbedding.fromSessionFit(SESSION, FITRECORD, 'Area', AREA)
%   constructs a canonical count object and attaches FITRECORD.model without
%   fitting. SESSION must carry the original counts and all explicit IDs.
    p = inputParser;
    p.addParameter('Area', "");
    p.addParameter('Method', "");
    p.addParameter('SourceID', "unknown");
    p.parse(varargin{:});

    assert(isstruct(session) && isscalar(session) && ...
        all(isfield(session, {'counts', 'time', 'unitIds', 'area', ...
        'trialIds', 'groupIds', 'animal', 'session'})), ...
        'NeuralEmbedding:MissingSource', ...
        'Provide original counts, time, unit/area/trial/group IDs, animal and session.');
    assert(isstruct(fitRecord) && isscalar(fitRecord) && ...
        isfield(fitRecord, 'model') && ~isempty(fitRecord.model), ...
        'NeuralEmbedding:FitRecord', 'FITRECORD must contain a full-data fitted model.');
    area = string(p.Results.Area);
    assert(isscalar(area) && strlength(area) > 0, 'NeuralEmbedding:Area', ...
        'Explicitly specify the source fit area.');
    method = string(fitRecord.model.method);
    assert(strlength(string(p.Results.Method)) == 0 || ...
        strcmpi(string(p.Results.Method), method), 'NeuralEmbedding:Method', ...
        'Requested method does not match the fitted model.');
    assert(~isfield(fitRecord, 'role') || strcmpi(string(fitRecord.role), 'fullData'), ...
        'NeuralEmbedding:FitRole', 'Outer-fold models cannot become full-data fits.');

    % The constructor does not accept run-specific phase or outcome fields.
    % Keep only canonical reader inputs; do not manufacture missing IDs.
    fields = {'counts', 'time', 'unitIds', 'area', 'trialIds', 'groupIds', ...
        'animal', 'session', 'condition', 'fs'};
    record = struct();
    for kk = 1:numel(fields)
        f = fields{kk};
        if isfield(session, f)
            record.(f) = session.(f);
        end
    end
    if ~isfield(record, 'condition')
        if isfield(session, 'conditions')
            record.condition = string(session.conditions);
        else
            record.condition = repmat("unspecified", numel(datareader.trials(record.counts)), 1);
        end
    end
    % A fitted model treats each supplied count column as one physical bin.
    % Rebinning the input during reconstruction would alter its likelihood.
    if iscell(record.time)
        sampleWidthMs = 1000*diff(record.time{1}(1:2));
    else
        sampleWidthMs = 1000*diff(record.time(1:2));
    end
    assert(abs(sampleWidthMs-fitRecord.model.options.binWidthMs) < 1e-8, ...
        'NeuralEmbedding:BinWidth', ...
        'The original source time grid differs from the fitted count-bin width.');
    pFit = fitRecord.model.options;
    % A session may contain several areas, while this fit was trained on
    % just the selected area. The constructor receives full source IDs;
    % ATTACHMODEL subsequently verifies the fit's area-specific IDs.
    pFit.unitIds = [];
    pFit.binWidthMs = fitRecord.model.options.binWidthMs;
    % The constructor's fit options are configuration, not a fit trigger.
    obj = NeuralEmbedding(record, 'fitOptions', pFit);
    obj.aMask = area;
    obj.NumPC = pFit.dimension;
    obj.attachModel(area, fitRecord.model, 'SourceID', p.Results.SourceID);
    if isfield(session, 'phase')
        obj.Meta.Phase = string(session.phase);
    end
end
