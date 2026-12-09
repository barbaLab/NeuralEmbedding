function out = plotCVQuality(cv, varargin)
% PLOTCVQUALITY Cross-validation scores by rank with per-fold quality status.
%   OUT = reporting.plotCVQuality(CV) reads CV = embedding.crossValidate(...)
%   with design "flat" and draws one method, without refitting:
%     a  held-out score of every fold by candidate rank. Filled
%        markers passed fit quality, open markers were flagged, crosses were
%        rejected or failed. The line joins rank means; the selected rank is
%        circled.
%     b  fold outcomes by rank: accepted and passing, accepted but flagged,
%        rejected or failed
%     c  (with 'Gate') agreement between the full-data fit and each fold
%        model (Q9), with the policy threshold
%   Name-value options: 'Method' (default: the first of CV.methods), 'Gate'
%   (embedding.cvGate output), 'Dimension' (rank of an analysed full-data
%   fit, drawn as a vertical line), 'Title', 'Visible'. OUT has fields
%   figure, panels and source.
%
%   See also embedding.crossValidate, embedding.cvGate,
%   reporting.plotFitQuality.
    p = inputParser;
    p.addParameter('Method', "");
    p.addParameter('Gate', []);
    p.addParameter('Dimension', NaN);
    p.addParameter('Title', "");
    p.addParameter('Visible', "on");
    p.parse(varargin{:});
    assert(isstruct(cv) && all(isfield(cv, {'summary', 'byDimension', 'design', 'methods'})) && ...
        cv.design == "flat", 'reporting:CVQuality', 'Pass the output of embedding.crossValidate with design "flat".');
    method = string(p.Results.Method);
    if strlength(method) == 0
        method = cv.methods(1);
    end
    S = cv.summary(cv.summary.method == method, :);
    B = cv.byDimension(cv.byDimension.method == method, :);
    selected = cv.selectedDimension(cv.methods == method);
    gate = p.Results.Gate;
    dimension = p.Results.Dimension;
    if isempty(dimension) || ~isfinite(dimension)
        if ~isempty(gate)
            dimension = gate.dimension;
        end
    end
    nPanels = 2+~isempty(gate);
    fig = figure('Name', 'CV quality', 'Color', 'w', 'Visible', char(string(p.Results.Visible)));
    layout = tiledlayout(fig, 1, nPanels, 'TileSpacing', 'compact', 'Padding', 'compact');
    heading = string(p.Results.Title);
    if strlength(heading) == 0
        heading = method + " " + string(cv.score.name);
    end
    if ~isempty(gate)
        heading = heading + sprintf(" | gate at rank %d: %s", gate.dimension, upper(gate.status));
        if ~isempty(gate.reasons)
            heading = heading + newline + strjoin(gate.reasons, ", ");
        end
    end
    title(layout, heading, 'Interpreter', 'none');
    panels = gobjects(nPanels, 1);

    panels(1) = nexttile(layout);
    hold(panels(1), 'on');
    ok = S.fitAccepted & S.inferenceStatus == "ok" & isfinite(S.score);
    jitter = .08*(S.fold-mean(unique(S.fold)));
    pass = ok & S.qualityStatus == "pass";
    flagged = ok & S.qualityStatus == "flag";
    other = ok & ~pass & ~flagged;
    scatter(panels(1), S.dimension(pass)+jitter(pass), S.score(pass), 36, [.2 .45 .75], 'filled', ...
        'DisplayName', 'quality pass');
    scatter(panels(1), S.dimension(flagged)+jitter(flagged), S.score(flagged), 36, [.85 .35 .2], ...
        'DisplayName', 'quality flag', 'LineWidth', 1.2);
    scatter(panels(1), S.dimension(other)+jitter(other), S.score(other), 36, [.5 .5 .5], ...
        'DisplayName', 'not assessed');
    failedRows = ~ok;
    if any(failedRows)
        base = min(S.score(ok), [], 'omitnan');
        if isempty(base) || ~isfinite(base), base = 0; end
        scatter(panels(1), S.dimension(failedRows)+jitter(failedRows), repmat(base, nnz(failedRows), 1), ...
            50, 'k', 'x', 'DisplayName', 'rejected or failed (drawn at minimum)');
    end
    plot(panels(1), B.dimension, B.meanScore, '-k', 'DisplayName', 'mean of scored folds');
    if isfinite(selected)
        k = B.dimension == selected;
        plot(panels(1), B.dimension(k), B.meanScore(k), 'ko', 'MarkerSize', 14, 'LineWidth', 1.5, ...
            'DisplayName', "selected rank " + selected);
    end
    if isfinite(dimension)
        xline(panels(1), dimension, '--', "analysed rank " + dimension, 'Color', [.4 .4 .4], ...
            'HandleVisibility', 'off');
    end
    xticks(panels(1), B.dimension);
    xlabel(panels(1), 'Candidate rank');
    scoreName = "score";
    if any(ok)
        scoreName = string(S.scoreName(find(ok, 1)));
    end
    ylabel(panels(1), "Held-out " + scoreName);
    legend(panels(1), 'Location', 'best', 'Box', 'off', 'Interpreter', 'none');
    title(panels(1), 'a  Fold scores and quality');

    panels(2) = nexttile(layout);
    counts = zeros(height(B), 3);
    for k = 1:height(B)
        rows = S(S.dimension == B.dimension(k), :);
        accepted = rows.fitAccepted & rows.inferenceStatus == "ok";
        counts(k, :) = [nnz(accepted & rows.qualityStatus == "pass"), ...
            nnz(accepted & rows.qualityStatus ~= "pass"), nnz(~accepted)];
    end
    h = bar(panels(2), B.dimension, counts, 'stacked');
    h(1).FaceColor = [.2 .45 .75]; h(2).FaceColor = [.85 .35 .2]; h(3).FaceColor = [.3 .3 .3];
    legend(panels(2), {'accepted, quality pass', 'accepted, flagged or not assessed', ...
        'rejected or failed'}, 'Location', 'southoutside', 'Box', 'off');
    xticks(panels(2), B.dimension);
    xlabel(panels(2), 'Candidate rank'); ylabel(panels(2), 'Folds');
    title(panels(2), 'b  Fold outcomes');

    source = struct('summary', S, 'byDimension', B, 'foldAgreement', table());
    if ~isempty(gate)
        panels(3) = nexttile(layout);
        A = gate.foldAgreement;
        if ~isempty(A)
            bar(panels(3), A.fold, A.meanCos2, 'FaceColor', [.45 .65 .45]);
            hold(panels(3), 'on');
            yline(panels(3), gate.policy.minFoldAgreement, '--r', 'threshold', ...
                'LabelHorizontalAlignment', 'left');
            plot(panels(3), A.fold, A.chance, 'k_', 'MarkerSize', 18, 'LineWidth', 1.5);
            ylim(panels(3), [0 1]);
            source.foldAgreement = A;
        else
            text(panels(3), .5, .5, 'No fold loadings stored', 'HorizontalAlignment', 'center');
        end
        xlabel(panels(3), 'Fold'); ylabel(panels(3), 'Mean cos^2 of principal angles');
        title(panels(3), sprintf('c  Q9 full fit vs fold models (rank %d)', gate.dimension));
    end
    out = struct('figure', fig, 'panels', panels, 'source', source);
end
