function figures = plotEmbeddingValidation(report, varargin)
% PLOTEMBEDDINGVALIDATION Draw descriptive nested-CV summaries with gramm.
%   FIGURES = reporting.plotEmbeddingValidation(REPORT, 'Panels', KEYS)
%   reads only frozen tables. Each returned panel contains a gramm object,
%   a figure handle, the exact plotted source table and a status message.
%   No significance tests or biological confidence intervals are computed.
%   'Phases' names the two session phases the pairedSessions panel pairs,
%   in plotting order (default ["pre", "post"], compared case-insensitively).
    p = inputParser;
    p.addParameter('Panels', ["performance", "pairedSessions", "selectedRank", ...
        "rankCoverage", "fitHealth", "sampling", "provenance"]);
    p.addParameter('Visible', "on");
    p.addParameter('Phases', ["pre", "post"], @(v)numel(string(v)) == 2);
    p.parse(varargin{:});
    assert(isstruct(report) && isfield(report, 'outerFolds') && ...
        isfield(report, 'metadata'), 'reporting:Schema', 'Pass a normalized report.');
    assert(exist('gramm', 'class') == 8 || exist('gramm', 'file') == 2, ...
        'reporting:MissingGramm', ...
        'Validation graphics require gramm on the MATLAB path. Install it separately.');
    panels = string(p.Results.Panels);
    supported = ["performance", "pairedSessions", "selectedRank", ...
        "rankCoverage", "fitHealth", "sampling", "provenance", "mse"];
    assert(all(ismember(panels, supported)), 'reporting:Panel', ...
        'Unknown panel. Valid options: %s', strjoin(supported, ', '));
    figures = struct();
    for panel = panels(:)'
        phases = lower(string(p.Results.Phases(:)'));
        [source, x, y, color, xLabel, yLabel, note, drawLines] = prepare(panel, report, phases);
        isUnavailable = isempty(source);
        if isUnavailable
            source = table("not available", 1, "unavailable", ...
                'VariableNames', {'category', 'count', 'status'});
            x = source.category;
            y = source.count;
            color = source.status;
            note = note + " No valid input for this panel; no zero-effect estimate is implied.";
            drawLines = false;
        end
        fig = figure('Name', char("Validation: " + panel), ...
            'Visible', char(string(p.Results.Visible)), 'Color', 'w');
        try
            categories = categorical(x);
            if panel == "pairedSessions"
                categories = categorical(x, phases, 'Ordinal', true);
            end
            g = gramm('x', categories, 'y', double(y(:)), 'color', categorical(color));
            if drawLines
                g.geom_line();
            end
            g.geom_point();
            if panel == "performance" && ~isUnavailable
                % gramm does not extend the axis to a reference line, so include zero.
                yLimits = [min([y(:); 0]), max([y(:); 0])];
                yPad = 0.05*max(diff(yLimits), 0.1);
                g.axe_property('YLim', yLimits + [-yPad, yPad]);
            end
            g.set_names('x', char(xLabel), 'y', char(yLabel), 'color', 'Grouping/status');
            heading = panel + ": descriptive validation";
            if isUnavailable
                heading = panel + ": data unavailable";
            end
            % gramm omits the legend for a single level, so name it in the title.
            levels = unique(string(color));
            if isscalar(levels)
                heading = heading + " [" + levels + "]";
            end
            g.set_title(char(heading));
            g.draw();
            if panel == "performance" && ~isUnavailable
                % Zero is the training-baseline prediction; negative scores stay visible.
                % geom_hline draws nothing on this categorical axis, so use yline.
                for axisHandle = g.facet_axes_handles(:)'
                    yline(axisHandle, 0, 'k--');
                end
            end
            % No fold-level error bars: folds share training data and animals.
        catch ex
            if isgraphics(fig)
                close(fig);
            end
            error('reporting:GrammPlot', 'gramm failed for panel %s: %s', panel, ex.message);
        end
        figures.(char(panel)) = struct('handle', fig, 'gramm', g, ...
            'source', source, 'status', "drawn", 'note', note);
    end
end

function [source, x, y, color, xName, yName, note, lines] = prepare(panel, r, phases)
    source = table();
    x = strings(0, 1);
    y = zeros(0, 1);
    color = strings(0, 1);
    xName = "Condition";
    yName = "Value";
    note = "Outer-fold points are technical evaluations, not animal replicates.";
    lines = false;
    f = r.outerFolds;
    switch panel
        case {"performance", "mse"}
            xName = "Area / method / session";
            yName = "Held-out R2 relative to training baselines";
            if panel == "mse"
                yName = "Held-out MSE (score space in metadata)";
            end
            if isempty(f)
                return;
            end
            ok = f.status == "valid";
            f = f(ok, :);
            if isempty(f)
                return;
            end
            label = f.area + "/" + f.method + "/" + f.session;
            if panel == "performance"
                n = height(f);
                source = [table(label, f.r2Constant, repmat("constant", n, 1), f.animal, ...
                    f.phase, f.outerFold, 'VariableNames', ...
                    {'category', 'score', 'baseline', 'animal', 'phase', 'outerFold'}); ...
                    table(label, f.r2Event, repmat("event template", n, 1), f.animal, ...
                    f.phase, f.outerFold, 'VariableNames', ...
                    {'category', 'score', 'baseline', 'animal', 'phase', 'outerFold'})];
                x = source.category; y = source.score;
                color = source.baseline;
            else
                source = table(label, f.mse, f.method, f.animal, f.phase, ...
                    f.outerFold, 'VariableNames', ...
                    {'category', 'score', 'method', 'animal', 'phase', 'outerFold'});
                x = source.category; y = source.score; color = source.method;
            end
            note = note + " Negative R2 is retained; MSE scales may differ between sessions.";
        case 'pairedSessions'
            xName = "Phase";
            yName = "Animal-mean held-out R2 vs constant baseline";
            s = r.groupSummaries;
            if isempty(s)
                return;
            end
            s = s(ismember(lower(s.phase), phases) & ...
                isfinite(s.r2Constant) & s.nValidSessions > 0 & s.animal ~= "unknown", :);
            if isempty(s)
                return;
            end
            pairID = s.animal + "|" + s.area + "|" + s.method + "|" + s.runID;
            supported = unique(pairID);
            paired = false(height(s), 1);
            for k = supported'
                keep = pairID == k;
                if all(ismember(phases, lower(s.phase(keep))))
                    paired(keep) = true;
                end
            end
            s = s(paired, :);
            if isempty(s)
                return;
            end
            s.category = lower(s.phase);
            s.group = s.animal + " / " + s.area + " / " + s.method;
            source = sortrows(s, {'group', 'category'});
            x = source.category; y = source.r2Constant; color = source.group;
            lines = true;
            note = "Equal-animal summaries from available sessions; only matched animals shown. Unmatched records remain in groupSummaries.csv.";
        case 'selectedRank'
            xName = "Area / method"; yName = "Selected dimension (outer tuning)";
            if isempty(f)
                return;
            end
            f = f(isfinite(f.dimension), :);
            if isempty(f)
                return;
            end
            source = table(f.area + " / " + f.method, f.dimension, ...
                f.phase, f.animal, f.session, f.outerFold, ...
                'VariableNames', {'category', 'dimension', 'phase', 'animal', 'session', 'outerFold'});
            x = source.category; y = source.dimension; color = source.phase;
            note = "Selected ranks depend on candidate-fit availability; they are not intrinsic dimensions. Final full-data fits are exported separately.";
        case 'rankCoverage'
            xName = "Area / method / candidate rank"; yName = "Outer fold + inner fold / 100";
            c = r.innerCandidates;
            if isempty(c)
                note = "Unavailable: no complete inner-candidate matrices were provided.";
                return;
            end
            source = c;
            source.category = c.area + "/" + c.method + "/d=" + string(c.dimension);
            source.plotRow = c.outerFold + c.innerFold/100;
            x = source.category; y = source.plotRow; color = c.status;
            note = "Each point is an attempted inner candidate. Inf losses remain in source; nonfinite candidates are not discarded.";
        case 'fitHealth'
            xName = "Area / method / phase"; yName = "Outer fold index";
            if isempty(f)
                return;
            end
            source = f;
            source.category = f.area + " / " + f.method + " / " + f.phase;
            x = source.category; y = source.outerFold; color = source.status;
            note = "Convergence, failure and partial results are separate statuses; no failed fold is scored as zero.";
        case 'sampling'
            xName = "Area / method / phase"; yName = "Number of recorded units or test trials";
            if isempty(f)
                return;
            end
            support = isfinite(f.nUnits) | isfinite(f.nTestTrials);
            f = f(support, :);
            if isempty(f)
                return;
            end
            n = height(f);
            label = f.area + " / " + f.method + " / " + f.phase;
            source = [table(label, f.nUnits, repmat("units", n, 1), f.animal, ...
                f.session, f.outerFold, 'VariableNames', ...
                {'category', 'count', 'kind', 'animal', 'session', 'outerFold'}); ...
                table(label, f.nTestTrials, repmat("test trials", n, 1), f.animal, ...
                f.session, f.outerFold, 'VariableNames', ...
                {'category', 'count', 'kind', 'animal', 'session', 'outerFold'})];
            source = source(isfinite(source.count), :);
            x = source.category; y = source.count; color = source.kind;
            note = "Different supports share a numeric axis; use source CSV for separate count distributions. Unknown counts are not imputed.";
        case 'provenance'
            xName = "Dependence/split provenance"; yName = "Number of outer-fold evaluations";
            if isempty(f)
                return;
            end
            keys = unique(f.provenanceStatus, 'stable');
            counts = arrayfun(@(k)sum(f.provenanceStatus == k), keys);
            source = table(keys, counts, 'VariableNames', {'category', 'count'});
            x = source.category; y = source.count;
            color = x;
            note = "Provenance status is not a predictive score. See integrity.csv for missing jobs and caveats.";
    end
end
