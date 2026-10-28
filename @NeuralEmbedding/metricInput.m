function in = metricInput(obj, metadata)
% METRICINPUT Adapt current selection through the saved model, without refit.
% Meta.MetricMetadata or the argument supplies phase, original/group IDs,
% validated unit matching, TaskEpoch and events. No biological labels guessed.
    if nargin < 2
        metadata = struct();
    end
    assert(isscalar(obj), 'metrics:Input', 'Adapt one animal/session object at a time.');
    slots = find(ismember(obj.UArea, obj.aMask_));
    assert(numel(slots) == 1, 'metrics:Area', 'Select exactly one area for metric adaptation.');
    model = obj.Models_{slots};
    assert(~isempty(model) && isfield(model, 'schemaVersion') && model.schemaVersion == 2, ...
        'metrics:Migration', 'Fit PCA/FA/GPFA through the revised API before computing metrics.');
    selected = find(obj.cMask);
    am = obj.aMask;
    masks = obj.tMask(obj.cMask);
    if obj.Reproject
        masks = cellfun(@(x)true(size(x)), masks, 'UniformOutput', false);
    end
    counts = cell(numel(selected), 1);
    for j = 1:numel(selected)
        counts{j} = obj.P_{selected(j)}(am(:, 1), masks{j});
    end
    base = struct('AnimalID', string(obj.Animal), 'SessionID', string(obj.Session), 'Phase', "unspecified", ...
        'Area', obj.UArea(slots), 'ConditionID', string(obj.Conditions(selected)), ...
        'TrialID', "row"+string(selected), 'fitTrialIDs', strings(0, 1));
    if ~isempty(obj.TrialIds)
        base.TrialID = obj.TrialIds(selected);
    end
    if ~isempty(obj.GroupIds)
        base.GroupID = obj.GroupIds(selected);
    end
    if isfield(obj.Meta, 'MetricMetadata')
        fields = fieldnames(obj.Meta.MetricMetadata);
        for j = 1:numel(fields)
            base.(fields{j}) = obj.Meta.MetricMetadata.(fields{j});
        end
    end
    fields = fieldnames(metadata);
    for j = 1:numel(fields)
        base.(fields{j}) = metadata.(fields{j});
    end
    % Full-object metadata vectors are subset using the current condition mask.
    for field = ["TrialID", "OriginalTrialID", "GroupID", "Outcome", "Phase", "ConditionID", "TaskEpoch", ...
        "events", "valid"]
        if isfield(base, field) && numel(base.(field)) == obj.nTrial && obj.nTrial ~= numel(selected)
            base.(field) = base.(field)(selected);
        end
    end
    if isfield(model, 'trainingTrialIDs')
        base.fitTrialIDs = model.trainingTrialIDs;
    end
    inference = embedding.infer(model, counts, [], obj.UnitIds(am(:, 1)));
    in = metrics.fromEmbedding(model, inference, counts, obj.TrialTime, base);
    in.metadata.adapter = 'NeuralEmbedding.metricInput: frozen-model inference on current selection';
end
