function cv = validateEmbedding(obj, methodNames, dimensions, varargin)
% VALIDATEEMBEDDING Run independent nested CV on selected count trials.
%   CV = OBJ.VALIDATEEMBEDDING(METHODNAMES, DIMENSIONS, CVOPTIONS) explicitly
%   fits fold models and stores their original results separately from the
%   descriptive model. CVOPTIONS is passed to embedding.cvOptions.
%   A split policy must be stated; unspecified overlap provenance is flagged.
    assert(isscalar(obj) && sum(ismember(obj.UArea, obj.aMask_)) == 1, ...
        'NeuralEmbedding:Area', 'Select exactly one area.');
    assert(isscalar(varargin) && isstruct(varargin{1}), ...
        'NeuralEmbedding:CVOptions', 'Pass one explicit embedding.cvOptions struct.');
    options = varargin{1};
    assert(isfield(options, 'foldMode') || isfield(options, 'splitRegistry') || ...
        isfield(options, 'outerFoldId'), 'NeuralEmbedding:SplitPolicy', ...
        'Specify blocked/random folds, a split registry or explicit outer IDs.');
    options = embedding.cvOptions(options);
    assert(~obj.Reproject && obj.postkern == 0 && all(obj.cMask) && ...
        all(cellfun(@(x)all(x(:)), obj.tMask)), ...
        'NeuralEmbedding:TrialSelection', ...
        'Validation requires all trials and an unmasked binned time window.');
    area = obj.UArea(ismember(obj.UArea, obj.aMask_));
    selected = obj.Area == area;
    if area == "AllNeurons"
        selected(:) = true;
    end
    options.fitOptions.binWidthMs = obj.BinWidth;
    options.fitOptions.transform = 'none';
    if obj.useSqrt
        options.fitOptions.transform = 'sqrt';
    end
    options.fitOptions.standardize = obj.zscore;
    options.fitOptions.minRateHz = obj.FRateLim;
    options.fitOptions.minActiveTrialFraction = obj.acceptanceRatio;
    options.fitOptions.unitIds = obj.UnitIds(selected);
    if isempty(options.groupIds) && isempty(options.splitRegistry)
        options.groupIds = obj.GroupIds;
    end
    counts = cellfun(@(x)x(selected, :), obj.P_, 'UniformOutput', false);
    cv = embedding.crossValidate(counts, methodNames, dimensions, options);
    if ~isfield(cv, 'provenanceStatus')
        cv.provenanceStatus = "unverifiedAcquisitionGroups";
        if isempty(options.splitRegistry)
            warning('NeuralEmbedding:Provenance', ...
                'No audited split registry: acquisition overlap is not verified.');
        end
    end
    obj.attachValidation(cv, area, 'Scope', "withinSession");
end
