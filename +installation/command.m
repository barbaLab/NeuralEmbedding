function value = command(executable, arguments, windows)
% COMMAND Quote process arguments without interpreting paths as shell code.
    if nargin < 3
        windows = ispc;
    end
    tokens = [string(executable), reshape(string(arguments), 1, [])];
    assert(~any(arrayfun(@(token)any(ismember(double(char(token)), [0 10 13])), tokens)), ...
        'installation:Command', 'Process arguments cannot contain line breaks or NUL.');
    if windows
        assert(~any(contains(tokens, [char(34), "%", "!"])), 'installation:Command', ...
            'Windows process arguments cannot contain double quotes, percent signs or exclamation marks.');
        tokens = char(34) + tokens + char(34);
        value = char(join(tokens, " "));
    else
        quote = string(char(39));
        tokens = quote + replace(tokens, quote, quote+char(34)+quote+char(34)+quote) + quote;
        value = char(join(tokens, " "));
    end
end
