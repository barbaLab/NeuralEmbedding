function out = plotQualityCohort(T, varargin)
% PLOTQUALITYCOHORT Pass/flag map of quality checks across sessions.
%   OUT = reporting.plotQualityCohort(T) draws T = reporting.fitQualityTable(...)
%   as a sessions-by-checks map (blue pass, orange flag, grey not
%   applicable) with each session's overall status in the right column.
%   Name-value options:
%     'Label'    columns of T joined to label rows (default: all leading
%                label columns)
%     'GroupBy'  one column of T (for example Phase); a summary panel shows
%                the fraction of flagged records per group, so an imbalance
%                of flagged fits between groups is visible before any
%                biological comparison
%     'Title', 'Visible'
%   OUT has fields figure, panels and source.
%
%   See also reporting.fitQualityTable, reporting.plotFitQuality.
    p = inputParser;
    p.addParameter('Label', strings(0, 1));
    p.addParameter('GroupBy', "");
    p.addParameter('Title', "Fit quality across sessions");
    p.addParameter('Visible', "on");
    p.parse(varargin{:});
    assert(istable(T) && ismember('status', T.Properties.VariableNames), ...
        'reporting:QualityCohort', 'Pass reporting.fitQualityTable output.');
    names = string(T.Properties.VariableNames);
    passedCols = names(endsWith(names, "_passed"));
    checks = erase(passedCols, "_passed");
    labelCols = string(p.Results.Label);
    if isempty(labelCols)
        first = find(names == "status", 1);
        labelCols = names(1:first-1);
    end
    rowLabels = strings(height(T), 1);
    for ii = 1:height(T)
        parts = strings(1, numel(labelCols));
        for k = 1:numel(labelCols)
            parts(k) = string(T.(labelCols(k))(ii));
        end
        rowLabels(ii) = strjoin(parts, " ");
    end
    M = nan(height(T), numel(checks)+1);
    for k = 1:numel(checks)
        M(:, k) = T.(passedCols(k));
    end
    M(:, end) = double(string(T.status) == "pass");
    M(string(T.status) == "notAssessed", end) = NaN;

    group = string(p.Results.GroupBy);
    hasGroup = strlength(group) > 0;
    fig = figure('Name', 'Quality cohort', 'Color', 'w', 'Visible', char(string(p.Results.Visible)));
    layout = tiledlayout(fig, 1, 1+hasGroup, 'TileSpacing', 'compact', 'Padding', 'compact');
    title(layout, string(p.Results.Title), 'Interpreter', 'none');
    panels = gobjects(1+hasGroup, 1);
    panels(1) = nexttile(layout);
    image(panels(1), colorIndex(M));
    colormap(panels(1), [.85 .85 .85; .85 .35 .2; .2 .45 .75]);
    set(panels(1), 'YTick', 1:height(T), 'YTickLabel', rowLabels, 'XTick', 1:numel(checks)+1, ...
        'XTickLabel', [checks, "OVERALL"], 'XTickLabelRotation', 45, 'TickLabelInterpreter', 'none', ...
        'FontSize', 7);
    xline(panels(1), numel(checks)+.5, 'k', 'LineWidth', 1.5);
    title(panels(1), 'blue pass, orange flag, grey not applicable');

    source = struct('map', M, 'checks', checks, 'rows', rowLabels, 'groups', table());
    if hasGroup
        panels(2) = nexttile(layout);
        g = string(T.(group));
        levels = unique(g, 'stable');
        fraction = zeros(numel(levels), 1);
        count = zeros(numel(levels), 1);
        for k = 1:numel(levels)
            in = g == levels(k) & string(T.status) ~= "notAssessed";
            count(k) = nnz(in);
            fraction(k) = mean(string(T.status(in)) == "flag");
        end
        bar(panels(2), categorical(levels, levels), fraction, 'FaceColor', [.85 .35 .2]);
        for k = 1:numel(levels)
            text(panels(2), k, fraction(k), sprintf('n=%d', count(k)), ...
                'HorizontalAlignment', 'center', 'VerticalAlignment', 'bottom');
        end
        ylim(panels(2), [0 1]);
        ylabel(panels(2), 'Fraction of assessed fits flagged');
        title(panels(2), "Flagged fits by " + group, 'Interpreter', 'none');
        source.groups = table(levels, count, fraction, 'VariableNames', {'group', 'nAssessed', 'fractionFlagged'});
    end
    out = struct('figure', fig, 'panels', panels, 'source', source);
end

function C = colorIndex(M)
% colorIndex 1 not applicable, 2 flag, 3 pass (indexed colormap).
    C = ones(size(M));
    C(M == 0) = 2;
    C(M == 1) = 3;
end
