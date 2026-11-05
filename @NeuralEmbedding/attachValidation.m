function entry = attachValidation(obj, cv, area, varargin)
% ATTACHVALIDATION Preserve original nested-CV records without fitting.
%   ENTRY = OBJ.ATTACHVALIDATION(CV, AREA, 'Scope', SCOPE)
%   stores a full crossValidate result for the specified area and all its
%   trials. An unlabeled summary-only table is not a complete CV record.
    p = inputParser;
    p.addParameter('Scope', "withinSession");
    p.addParameter('SourceID', "unknown");
    p.parse(varargin{:});
    assert(isscalar(obj), 'NeuralEmbedding:Population', 'Store one session at a time.');
    area = string(area);
    assert(isscalar(area) && any(obj.UArea == area), 'NeuralEmbedding:Area', ...
        'The validation area does not exist in this object.');
    assert(isstruct(cv) && isscalar(cv) && ...
        all(isfield(cv, {'summary', 'folds', 'methods', 'outerFoldId'})) && ...
        istable(cv.summary) && iscell(cv.folds), ...
        'NeuralEmbedding:ValidationSchema', ...
        'Supply the complete embedding.crossValidate record, not a summary table.');
    assert(numel(cv.outerFoldId) == obj.nTrial, ...
        'NeuralEmbedding:TrialIdentity', 'Outer split length differs from the object trial count.');
    assert(numel(cv.folds) == height(cv.summary), ...
        'NeuralEmbedding:ValidationSchema', 'Fold details and summary rows disagree.');
    if isfield(cv, 'options') && isfield(cv.options, 'fitOptions')
        opts = cv.options.fitOptions;
        assert(abs(opts.binWidthMs-obj.BinWidth) < 1e-8, ...
            'NeuralEmbedding:BinWidth', 'Validation used a different bin width.');
        if ~isempty(opts.unitIds)
            mask = obj.Area == area;
            if area == "AllNeurons"
                mask(:) = true;
            end
            assert(isequal(string(opts.unitIds(:)), obj.UnitIds(mask)), ...
                'NeuralEmbedding:UnitOrder', 'Validation unit order does not match.');
        end
        if isfield(cv.options, 'groupIds') && ~isempty(cv.options.groupIds)
            assert(isequal(string(cv.options.groupIds(:)), obj.GroupIds(:)), ...
                'NeuralEmbedding:GroupIdentity', 'CV dependence groups differ.');
        end
    end
    status = "current";
    if isfield(cv, 'provenanceStatus')
        provenance = string(cv.provenanceStatus);
    else
        provenance = "unknown";
    end
    entry = struct('schemaVersion', 1, 'area', area, 'animal', string(obj.Animal), ...
        'session', string(obj.Session), 'scope', string(p.Results.Scope), ...
        'sourceID', string(p.Results.SourceID), 'status', status, ...
        'provenanceStatus', provenance, 'trialIds', obj.TrialIds(:), ...
        'groupIds', obj.GroupIds(:), 'unitIds', obj.UnitIds(obj.Area == area), ...
        'validation', cv, 'attachedUTC', string(datetime('now', 'TimeZone', 'UTC')));
    if area == "AllNeurons"
        entry.unitIds = obj.UnitIds(:);
    end
    obj.ValidationHistory_{end+1} = entry;
end
