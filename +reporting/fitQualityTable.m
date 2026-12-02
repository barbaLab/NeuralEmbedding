function T = fitQualityTable(qualities, labels)
% FITQUALITYTABLE One row per quality record, one column per check.
%   T = reporting.fitQualityTable(QUALITIES, LABELS) flattens a cell or struct
%   array of embedding.fitQuality records (or models carrying fitQuality)
%   into a table for export and for reporting.plotQualityCohort. LABELS is a
%   table with one row per record (for example Animal, Session, Phase, Area)
%   or a string vector; its columns lead the output.
%   For each check name the table holds <name>_value and <name>_passed
%   (missing when not applicable), plus status, policy and reasons.
%
%   See also embedding.fitQuality, reporting.plotQualityCohort.
    if isstruct(qualities)
        qualities = num2cell(qualities);
    end
    assert(iscell(qualities), 'reporting:FitQualityTable', 'Pass a cell or struct array of quality records.');
    n = numel(qualities);
    if nargin < 2 || isempty(labels)
        labels = table(string((1:n)'), 'VariableNames', {'label'});
    elseif ~istable(labels)
        labels = table(string(labels(:)), 'VariableNames', {'label'});
    end
    assert(height(labels) == n, 'reporting:FitQualityTable', 'One label row per record is required.');
    rows = cell(n, 1);
    for ii = 1:n
        q = qualities{ii};
        if isstruct(q) && isfield(q, 'fitQuality')
            q = q.fitQuality;
        end
        row = table(string(q.status), string(q.policy.name), strjoin(string(q.reasons), ";"), ...
            'VariableNames', {'status', 'policy', 'reasons'});
        if istable(q.checks) && height(q.checks) > 0
            for k = 1:height(q.checks)
                name = char(q.checks.name(k));
                value = q.checks.value(k);
                passed = double(q.checks.passed(k));
                if ~q.checks.applicable(k)
                    passed = NaN;
                end
                row.([name '_value']) = value;
                row.([name '_passed']) = passed;
            end
        end
        rows{ii} = row;
    end
    T = [labels, stackRows(rows)];
end

function T = stackRows(rows)
% stackRows Vertically join rows whose check columns may differ.
    names = {};
    for ii = 1:numel(rows)
        names = union(names, rows{ii}.Properties.VariableNames, 'stable');
    end
    for ii = 1:numel(rows)
        missing = setdiff(names, rows{ii}.Properties.VariableNames);
        for m = string(missing)
            rows{ii}.(m) = NaN;
        end
        rows{ii} = rows{ii}(:, names);
    end
    T = vertcat(rows{:});
end
