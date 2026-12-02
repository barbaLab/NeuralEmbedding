function result = fitQuality(obj, varargin)
% FITQUALITY Quality diagnostics of the attached models of the selected areas.
%   RESULT = OBJ.FITQUALITY() runs embedding.fitQuality on the model in each
%   selected area's slot, using the object's binned counts of all trials (the
%   population the full-data model was attached to). Nothing is refitted.
%   Name-value options:
%     'Policy'  name or struct for embedding.fitQualityPolicy (default
%               "default-v1")
%     'Plot'    true draws reporting.plotFitQuality for each area
%   RESULT is a struct array with fields animal, session, area, quality and
%   figure. A record stored in the model (model.fitQuality from
%   embedding.fitWithQuality) is not replaced; compare the two if needed.
%
%   See also embedding.fitQuality, reporting.plotFitQuality,
%   NeuralEmbedding.attachModel.
    p = inputParser;
    p.addParameter('Policy', "default-v1");
    p.addParameter('Plot', false);
    p.parse(varargin{:});
    if ~isscalar(obj)
        result = arrayfun(@(o)o.fitQuality(varargin{:}), obj, 'UniformOutput', false);
        result = [result{:}];
        return;
    end
    policy = p.Results.Policy;
    if ~isstruct(policy)
        policy = embedding.fitQualityPolicy(policy);
    end
    assert(all(obj.cMask) && ~obj.Reproject && obj.postkern == 0, 'NeuralEmbedding:TrialSelection', ...
        'Quality is judged on the full-data population; select all trials.');
    result = struct('animal', {}, 'session', {}, 'area', {}, 'quality', {}, 'figure', {});
    for slot = find(ismember(obj.UArea, obj.aMask_))'
        area = obj.UArea(slot);
        model = [];
        if numel(obj.Models_) >= slot
            model = obj.Models_{slot};
        end
        assert(~isempty(model), 'NeuralEmbedding:NoModel', ...
            'Area %s has no attached model; use attachModel or findEmbedding first.', area);
        areaMask = obj.Area == area;
        if area == "AllNeurons"
            areaMask = true(obj.nUnits, 1);
        end
        counts = cellfun(@(x)x(areaMask, :), obj.P_, 'UniformOutput', false);
        quality = embedding.fitQuality(model, counts, policy);
        fig = [];
        if p.Results.Plot
            plotted = reporting.plotFitQuality(quality, 'Title', ...
                sprintf('%s %s %s', string(obj.Animal), string(obj.Session), area));
            fig = plotted.figure;
        end
        result(end+1) = struct('animal', string(obj.Animal), 'session', string(obj.Session), ...
            'area', area, 'quality', quality, 'figure', fig); %#ok<AGROW>
    end
end
