function out = plotFitQuality(quality, varargin)
% PLOTFITQUALITY Diagnostic panels for one embedding.fitQuality record.
%   OUT = reporting.plotFitQuality(QUALITY) draws, from the stored record and
%   without refitting:
%     a  GP timescale per native latent with the floor and window limits
%     b  empirical latent roughness (bars) and the roughness implied by the
%        fitted timescale (markers), with the policy threshold
%     c  loading participation ratio per latent with the threshold; labels
%        give the largest single-unit share
%     d  private variance relative to its floor, all units sorted
%     e  native training latents of the stored example trials
%   QUALITY may also be a model carrying model.fitQuality.
%   Name-value options: 'Title' (text), 'Visible' ("on"/"off").
%   OUT has fields figure, panels (axes) and source (the plotted tables).
%   Native MATLAB graphics only; no optional toolbox is required.
%
%   See also embedding.fitQuality, reporting.plotCVQuality,
%   reporting.plotQualityCohort.
    p = inputParser;
    p.addParameter('Title', "");
    p.addParameter('Visible', "on");
    p.parse(varargin{:});
    if isstruct(quality) && isfield(quality, 'fitQuality')
        quality = quality.fitQuality;
    end
    assert(isstruct(quality) && isscalar(quality) && isfield(quality, 'status') && ...
        isfield(quality, 'checks'), 'reporting:FitQuality', 'Pass an embedding.fitQuality record.');
    fig = figure('Name', 'Fit quality', 'Color', 'w', 'Visible', char(string(p.Results.Visible)));
    layout = tiledlayout(fig, 3, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
    heading = string(p.Results.Title);
    if strlength(heading) == 0
        heading = quality.method + " fit quality";
    end
    reasons = "none";
    if ~isempty(quality.reasons)
        reasons = strjoin(string(quality.reasons), ", ");
    end
    title(layout, sprintf('%s: %s (policy %s v%s)\nfailed checks: %s', heading, ...
        upper(quality.status), quality.policy.name, quality.policy.version, reasons), ...
        'Interpreter', 'none');
    panels = gobjects(5, 1);
    if ~quality.applicable
        ax = nexttile(layout, [3 2]);
        axis(ax, 'off');
        text(ax, .5, .5, "Not assessed: " + strjoin(string(quality.reasons), ", "), ...
            'HorizontalAlignment', 'center', 'Interpreter', 'none');
        out = struct('figure', fig, 'panels', ax, 'source', struct());
        return;
    end
    L = quality.latents;
    policy = quality.policy;
    binMs = quality.support.binWidthMs;
    x = L.latent;

    panels(1) = nexttile(layout);
    if any(isfinite(L.timescaleMs))
        bar(panels(1), x, L.timescaleMs, 'FaceColor', [.35 .55 .8]);
        set(panels(1), 'YScale', 'log');
        hold(panels(1), 'on');
        yline(panels(1), policy.minTimescaleBins*binMs, '--r', 'floor', 'LabelHorizontalAlignment', 'left');
        yline(panels(1), binMs, ':k', '1 bin', 'LabelHorizontalAlignment', 'left');
        yline(panels(1), policy.maxTimescaleWindowFraction*quality.support.shortestTrialBins*binMs, ...
            '--', 'window', 'Color', [.5 .5 .5], 'LabelHorizontalAlignment', 'left');
    else
        text(panels(1), .5, .5, 'No GP timescales (not a GP model)', 'HorizontalAlignment', 'center');
    end
    xlabel(panels(1), 'Native latent'); ylabel(panels(1), 'Timescale (ms)');
    title(panels(1), 'a  Q1 timescales');

    panels(2) = nexttile(layout);
    if any(isfinite(L.roughness))
        bar(panels(2), x, L.roughness, 'FaceColor', [.8 .5 .3]);
        hold(panels(2), 'on');
        plot(panels(2), x, L.impliedRoughness, 'kd', 'MarkerFaceColor', 'k');
        yline(panels(2), policy.maxRoughness, '--r', 'threshold', 'LabelHorizontalAlignment', 'left');
        ylim(panels(2), [0 max([1.05; L.roughness; L.impliedRoughness], [], 'omitnan')]);
        legend(panels(2), {'empirical', 'implied by timescale'}, 'Location', 'northwest', 'Box', 'off');
    else
        text(panels(2), .5, .5, 'Not applicable', 'HorizontalAlignment', 'center');
    end
    xlabel(panels(2), 'Native latent'); ylabel(panels(2), 'Roughness (0 smooth, 1 white)');
    title(panels(2), 'b  Q2 latent roughness');

    panels(3) = nexttile(layout);
    bar(panels(3), x, L.participationUnits, 'FaceColor', [.4 .7 .45]);
    hold(panels(3), 'on');
    yline(panels(3), policy.minParticipationUnits, '--r', 'threshold', 'LabelHorizontalAlignment', 'left');
    for k = 1:numel(x)
        text(panels(3), x(k), L.participationUnits(k), sprintf('%.0f%%', 100*L.topUnitShare(k)), ...
            'HorizontalAlignment', 'center', 'VerticalAlignment', 'bottom', 'FontSize', 8);
    end
    xlabel(panels(3), 'Native latent'); ylabel(panels(3), 'Participation (units)');
    title(panels(3), sprintf('c  Q3 loading spread (of %d units; labels: top unit share)', ...
        quality.support.nUnits));

    panels(4) = nexttile(layout);
    U = sortrows(quality.units, 'ratioToFloor');
    semilogy(panels(4), 1:height(U), U.ratioToFloor, '.-', 'Color', [.45 .45 .45]);
    hold(panels(4), 'on');
    yline(panels(4), 1, '--r', 'floor', 'LabelHorizontalAlignment', 'left');
    xlabel(panels(4), 'Units (sorted)'); ylabel(panels(4), 'Private variance / floor');
    title(panels(4), sprintf('d  Q4 %d of %d units at floor', nnz(U.atFloor), height(U)));

    panels(5) = nexttile(layout, [1 2]);
    if ~isempty(quality.examples)
        hold(panels(5), 'on');
        colors = lines(height(L));
        offset = 0;
        for tt = 1:numel(quality.examples)
            z = quality.examples{tt};
            t = offset+(0:size(z, 2)-1);
            visibility = 'off';
            if tt == 1
                visibility = 'on';  % One legend entry per latent.
            end
            for k = 1:size(z, 1)
                plot(panels(5), t, z(k, :), 'Color', colors(k, :), 'HandleVisibility', visibility);
            end
            xline(panels(5), offset, ':k', 'HandleVisibility', 'off');
            offset = offset+size(z, 2);
        end
        legend(panels(5), "latent " + string(x), 'Location', 'eastoutside', 'Box', 'off');
        xlabel(panels(5), 'Bin (example training trials, concatenated)');
        ylabel(panels(5), 'Native latent');
    else
        axis(panels(5), 'off');
        text(panels(5), .5, .5, 'No stored example latents', 'HorizontalAlignment', 'center');
    end
    title(panels(5), 'e  Native latents of example training trials');
    out = struct('figure', fig, 'panels', panels, 'source', ...
        struct('latents', L, 'units', quality.units, 'checks', quality.checks));
end
