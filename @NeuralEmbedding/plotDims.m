function figures = plotDims(obj, varargin)
% PLOTDIMS Plot every pair of selected latent dimensions, two at a time.
%   FIGURES = OBJ.PLOTDIMS() draws, for each selected area, a lower-triangular
%   grid of 2-D panels: dimension i against dimension j for every pair of the
%   selected dimensions. Up to 40 selected trials closest to the median
%   trajectory (over the selected dimensions) are drawn, coloured by trial
%   time, with the mean trajectory in black.
%
%   Name-value options:
%     'Dims'       fitted dimensions to pair (default 1:min(4, rank));
%                  not limited by NumPC, never beyond the fitted rank
%     'MaxTrials'  maximum number of trials drawn (default 40)
%     'ColorBy'    "time" (default) or "condition"
%     'ShowMean'   true (default): mean trajectory; per condition with
%                  ColorBy "condition"
%     'Event'      event name from addEvents to mark on each drawn trial
%     'Renderer'   "auto" (default), "native" or "gramm". gramm draws trials
%                  coloured by condition in facets and is used by "auto" only
%                  when ColorBy is "condition" and gramm is on the path; it
%                  does not draw means. Time colouring always uses native
%                  graphics.
%     'Visible'    "on" (default) or "off"
%
%   FIGURES is a struct array (one per object and area) with fields figure,
%   area, dims, pairs, trialIndex (absolute trial indices drawn), renderer and
%   gramm (empty for native). Trajectories are the stored embedding: nothing
%   is refitted or re-inferred. With unequal trial time grids, trials are
%   taken in selection order instead of ranked against the median.
%
%   See also NeuralEmbedding.plot3, NeuralEmbedding.addEvents.
    p = inputParser;
    p.addParameter('Dims', []);
    p.addParameter('MaxTrials', 40);
    p.addParameter('ColorBy', "time");
    p.addParameter('ShowMean', true);
    p.addParameter('Event', "");
    p.addParameter('Renderer', "auto");
    p.addParameter('Visible', "on");
    p.parse(varargin{:});
    opts = p.Results;
    opts.ColorBy = validatestring(string(opts.ColorBy), ["time", "condition"]);
    opts.Renderer = validatestring(string(opts.Renderer), ["auto", "native", "gramm"]);
    validateattributes(opts.MaxTrials, {'numeric'}, {'scalar', 'integer', 'positive'});

    if ~isscalar(obj)
        figures = arrayfun(@(o)o.plotDims(varargin{:}), obj, 'UniformOutput', false);
        figures = [figures{:}];
        return;
    end

    hasGramm = exist('gramm', 'class') == 8 || exist('gramm', 'file') == 2;
    renderer = opts.Renderer;
    if renderer == "auto"
        renderer = "native";
        if opts.ColorBy == "condition" && hasGramm
            renderer = "gramm";
        end
    end
    assert(renderer == "native" || hasGramm, 'NeuralEmbedding:MissingGramm', ...
        'Renderer "gramm" requires gramm on the MATLAB path.');
    assert(renderer == "native" || opts.ColorBy == "condition", 'NeuralEmbedding:PlotOptions', ...
        'gramm draws condition colours only; use the native renderer for time colouring.');

    selectedTrials = find(obj.cMask);
    areaColumns = find(ismember(obj.UArea, obj.aMask_));
    assert(~isempty(selectedTrials) && ~isempty(areaColumns), 'NeuralEmbedding:Selection', ...
        'Select at least one trial and one area.');
    times = obj.TrialTime;
    conditions = repmat("all", numel(selectedTrials), 1);
    if numel(obj.Conditions) == obj.nTrial
        conditions = string(obj.Conditions(selectedTrials));
        conditions = conditions(:);
    end

    figures = struct('figure', {}, 'area', {}, 'dims', {}, 'pairs', {}, ...
        'trialIndex', {}, 'renderer', {}, 'gramm', {});
    for aa = areaColumns(:)'
        E = obj.E_(selectedTrials, aa);
        assert(all(cellfun(@(x)~isempty(x), E)), 'NeuralEmbedding:PlotRank', ...
            'Area %s has no stored embedding; fit or attach a model first.', obj.UArea(aa));
        rank = min(cellfun(@(x)size(x, 1), E));
        dims = opts.Dims;
        if isempty(dims)
            dims = 1:min(4, rank);
        end
        validateattributes(dims, {'numeric'}, {'vector', 'integer', 'positive'});
        dims = unique(dims(:)', 'stable');
        assert(numel(dims) >= 2 && max(dims) <= rank, 'NeuralEmbedding:PlotRank', ...
            'Choose at least two dimensions within the fitted rank (%d).', rank);
        pick = closestTrials(E, times, dims, min(opts.MaxTrials, numel(E)));
        pairs = nchoosek(dims, 2);
        heading = sprintf('%s %s %s', string(obj.Animal), string(obj.Session), obj.UArea(aa));
        events = trialEvents(obj, opts.Event, selectedTrials(pick), times(pick));
        if renderer == "gramm"
            [fig, g] = drawGramm(E(pick), conditions(pick), pairs, heading, opts);
        else
            fig = drawNative(E(pick), times(pick), conditions(pick), events, dims, heading, opts);
            g = [];
        end
        figures(end+1) = struct('figure', fig, 'area', obj.UArea(aa), 'dims', dims, ...
            'pairs', pairs, 'trialIndex', selectedTrials(pick), 'renderer', renderer, ...
            'gramm', g); %#ok<AGROW>
    end
end

function idx = closestTrials(E, times, dims, n)
% closestTrials Trials closest to the median trajectory over the chosen dimensions.
    sameGrid = all(cellfun(@(x, t)size(x, 2) == numel(t), E, times)) && ...
        all(cellfun(@(t)isequal(t(:), times{1}(:)), times));
    if ~sameGrid
        idx = (1:n)';
        return;
    end
    stack = cat(3, E{:});
    m = median(stack(dims, :, :), 3);
    distance = cellfun(@(x)sum((x(dims, :)-m).^2, 'all'), E);
    [~, order] = sort(distance);
    idx = order(1:n);
end

function events = trialEvents(obj, name, absoluteTrials, times)
% trialEvents Bin index of a named event in every drawn trial (NaN if absent).
    events = nan(numel(absoluteTrials), 1);
    if strlength(string(name)) == 0 || isempty(obj.Events_)
        return;
    end
    selected = obj.Events_([obj.Events_.Name] == string(name));
    for k = 1:numel(absoluteTrials)
        hit = selected([selected.Trial] == absoluteTrials(k));
        if ~isempty(hit)
            [~, events(k)] = min(abs(times{k}-hit(1).Ts));
        end
    end
end

function fig = drawNative(E, times, conditions, events, dims, heading, opts)
% drawNative Lower-triangular grid of 2-D trajectory panels.
    nd = numel(dims);
    fig = figure('Name', char("Dimensions: " + heading), 'Color', 'w', ...
        'Visible', char(string(opts.Visible)));
    layout = tiledlayout(fig, nd-1, nd-1, 'TileSpacing', 'compact', 'Padding', 'compact');
    title(layout, heading, 'Interpreter', 'none');
    levels = unique(conditions, 'stable');
    palette = lines(numel(levels));
    for jj = 2:nd
        for ii = 1:jj-1
            ax = nexttile(layout, (jj-2)*(nd-1)+ii);
            hold(ax, 'on');
            di = dims(ii);
            dj = dims(jj);
            for k = 1:numel(E)
                x = E{k}(di, :);
                y = E{k}(dj, :);
                if opts.ColorBy == "time"
                    t = times{k}(:)';
                    surface(ax, [x; x], [y; y], zeros(2, numel(x)), [t; t], ...
                        'FaceColor', 'none', 'EdgeColor', 'interp', 'LineWidth', .5);
                else
                    c = palette(levels == conditions(k), :);
                    plot(ax, x, y, 'Color', [c .35], 'LineWidth', .5);
                end
                if isfinite(events(k))
                    plot(ax, x(events(k)), y(events(k)), 'k.', 'MarkerSize', 8);
                end
            end
            if opts.ShowMean
                drawMeans(ax, E, conditions, levels, palette, di, dj, opts);
            end
            xlabel(ax, "Dim " + di);
            ylabel(ax, "Dim " + dj);
            axis(ax, 'tight');
            box(ax, 'on');
        end
    end
    if opts.ColorBy == "time"
        colormap(fig, parula);
        cb = colorbar(nexttile(layout, 1));
        cb.Layout.Tile = 'east';
        cb.Label.String = 'Trial time (s)';
    elseif numel(levels) > 1
        ax = nexttile(layout, 1);
        handles = gobjects(numel(levels), 1);
        for k = 1:numel(levels)
            handles(k) = plot(ax, NaN, NaN, 'Color', palette(k, :), 'LineWidth', 2);
        end
        lg = legend(ax, handles, levels, 'Interpreter', 'none');
        lg.Layout.Tile = 'east';
    end
end

function drawMeans(ax, E, conditions, levels, palette, di, dj, opts)
% drawMeans Mean trajectory overall (time colouring) or per condition.
    lengths = cellfun(@(x)size(x, 2), E);
    if any(lengths ~= lengths(1))
        return;  % A mean needs a shared time grid.
    end
    if opts.ColorBy == "time"
        stack = cat(3, E{:});
        m = mean(stack([di dj], :, :), 3);
        plot(ax, m(1, :), m(2, :), 'k', 'LineWidth', 2);
        return;
    end
    for k = 1:numel(levels)
        members = E(conditions == levels(k));
        if isempty(members), continue; end
        stack = cat(3, members{:});
        m = mean(stack([di dj], :, :), 3);
        plot(ax, m(1, :), m(2, :), 'Color', palette(k, :), 'LineWidth', 2.5);
    end
end

function [fig, g] = drawGramm(E, conditions, pairs, heading, opts)
% drawGramm Facetted gramm panels, one facet per dimension pair.
    nPairs = size(pairs, 1);
    X = cell(numel(E)*nPairs, 1);
    Y = X;
    facet = strings(numel(X), 1);
    color = strings(numel(X), 1);
    n = 0;
    for pp = 1:nPairs
        for k = 1:numel(E)
            n = n+1;
            X{n} = E{k}(pairs(pp, 1), :);
            Y{n} = E{k}(pairs(pp, 2), :);
            facet(n) = sprintf('Dim %d vs Dim %d', pairs(pp, 2), pairs(pp, 1));
            color(n) = conditions(k);
        end
    end
    fig = figure('Name', char("Dimensions: " + heading), 'Color', 'w', ...
        'Visible', char(string(opts.Visible)));
    g = gramm('x', X, 'y', Y, 'color', categorical(color));
    g.facet_wrap(categorical(facet, unique(facet, 'stable')), 'ncols', max(1, size(unique(pairs(:, 1)), 1)), ...
        'scale', 'independent');
    g.geom_line();
    g.set_names('x', 'Dim i', 'y', 'Dim j', 'color', 'Condition', 'column', '');
    g.set_title(char(heading));
    g.draw();
end
