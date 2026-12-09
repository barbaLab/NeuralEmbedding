function report = compareResults(actual, reference, options)
% COMPARERESULTS Recursive structural and numeric parity; metadata exclusions explicit.
%   report = performance.compareResults(candidate,reference,policy) checks
%   classes, shapes, struct fields, table schemas and all nested outputs.
%   Identifiers, masks, folds and seeds use exact equality. Floating outputs
%   use AbsTol + RelTol*abs(reference), preserving NaN/Inf classifications.
%   POLICY.IgnoreFields is an explicit list of volatile metadata only.
%   report.issues records the path to each discrepancy; scalar endpoint
%   agreement cannot conceal changed identities or convergence status.
    if nargin < 3
        options = struct();
    end
    d = struct('AbsTol', 1e-9, 'RelTol', 1e-8, 'IgnoreFields', ...
        {{'fitTimeUTC', 'createdUTC', 'iterationSeconds', 'matlabVersion'}});
    assert(isempty(setdiff(fieldnames(options), fieldnames(d))), 'performance:Options', 'Unknown parity option.');
    for f = string(fieldnames(d))'
        if ~isfield(options, f)
            options.(f) = d.(f);
        end
    end
    issues = compare(actual, reference, 'root', options);
    report = struct('passed', isempty(issues), 'issues', {issues}, 'policy', options);
end
function issues = compare(a, b, path, p)
    issues = {};
    if ~strcmp(class(a), class(b)) || ~isequal(size(a), size(b))
        issues = {sprintf('%s: type or size differs', path)};
        return
    end
    if istable(a)
        if ~isequal(a.Properties.VariableNames, ...
            b.Properties.VariableNames) || ~isequal(a.Properties.RowNames, b.Properties.RowNames)
            issues = {sprintf('%s: table schema differs', path)};
            return
        end
        for f = string(a.Properties.VariableNames), issues = [issues, compare(a.(f), b.(f), [path '.' char(f)], p)]; end  %#ok<AGROW>
    elseif isstruct(a)
        af = setdiff(fieldnames(a), p.IgnoreFields);
        bf = setdiff(fieldnames(b), p.IgnoreFields);
        if ~isequal(af, bf)
            issues = {sprintf('%s: fields differ (%s)', path, strjoin(setxor(af, bf), ', '))};
            return
        end
        for j = 1:numel(a)
            for f = string(af)', issues = [issues, compare(a(j).(f), b(j).(f), sprintf('%s(%d).%s', path, j, f), p)]; end  %#ok<AGROW>
        end
    elseif iscell(a)
        for j = 1:numel(a), issues = [issues, compare(a{j}, b{j}, sprintf('%s{%d}', path, j), p)]; end  %#ok<AGROW>
    elseif isnumeric(a)
        % Discrete decisions/identities must not be hidden by a numerical tolerance.
        exact = ~isfloat(a) || ~isempty(regexpi(path, ...
            '(id|ids|mask|fold|seed|dimension|index|count|converged|status)$', 'once'));
        if exact
            ok = isequaln(a, b);
        else
            finite = isfinite(a) & isfinite(b);
            ok = isequal(isnan(a), isnan(b)) && isequal(isinf(a), isinf(b)) && ...
                isequal(a(isinf(a)), ...
                    b(isinf(b))) && all(abs(a(finite)-b(finite)) <= p.AbsTol+p.RelTol*abs(b(finite)), 'all');
        end
        if ~ok
            issues = {sprintf('%s: values differ', path)};
        end
    else
        if ~isequaln(a, b)
            issues = {sprintf('%s: values differ', path)};
        end
    end
end
