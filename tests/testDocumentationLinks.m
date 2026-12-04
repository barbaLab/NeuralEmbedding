function tests = testDocumentationLinks
% testDocumentationLinks Resolve relative links and anchors in tracked Markdown.
%   Every relative link in a tracked .md file must name a tracked file or a
%   folder holding tracked files, and every #anchor must match a heading slug
%   (GitHub rules) or an explicit <a id> or <a name> in the target file.
%   Links with a URL scheme are not fetched. Vendored files under external/
%   are skipped because this repository does not edit them.
    tests = functiontests(localfunctions);
end

function testRelativeLinksResolve(t)
    root = fileparts(fileparts(mfilename('fullpath')));
    % One path per line; quotepath off keeps non-ASCII names unescaped.
    [status, listing] = system(sprintf('git -C "%s" -c core.quotepath=off ls-files', root));
    t.assumeEqual(status, 0, 'git is required to list tracked Markdown files.');
    tracked = strip(splitlines(string(listing)));
    tracked = tracked(strlength(tracked) > 0);
    markdown = tracked(endsWith(tracked, ".md", 'IgnoreCase', true) & ...
        ~startsWith(tracked, "external/"));
    t.assumeNotEmpty(markdown, 'No tracked Markdown files were listed.');

    anchors = containers.Map('KeyType', 'char', 'ValueType', 'any');
    problems = strings(0, 1);
    for file = markdown(:).'
        lines = splitlines(stripCode(fileread(fullfile(root, file))));
        for lineIdx = 1:numel(lines)
            for target = linkTargets(lines(lineIdx)).'
                reason = checkTarget(root, file, target, tracked, anchors);
                if strlength(reason) > 0
                    problems(end+1, 1) = sprintf("%s:%d -> %s (%s)", ...
                        file, lineIdx, target, reason); %#ok<AGROW>
                end
            end
        end
    end
    t.verifyEmpty(problems, sprintf('Broken Markdown links:\n%s', ...
        strjoin(problems, newline)));
end

function reason = checkTarget(root, file, target, tracked, anchors)
    % Return an empty string when TARGET resolves, otherwise the reason.
    reason = "";
    if ~isempty(regexp(target, '^([a-zA-Z][a-zA-Z0-9+.-]*:|//)', 'once'))
        return
    end
    parts = split(target, "#");
    linkPath = percentDecode(parts(1));
    anchor = "";
    if numel(parts) > 1
        anchor = percentDecode(join(parts(2:end), "#"));
    end

    if strlength(linkPath) == 0
        resolved = file;
    else
        resolved = normalizePath(fileparts(file), linkPath);
        if ismissing(resolved)
            reason = "outside the repository";
            return
        end
        resolved = regexprep(resolved, '/$', '');
        isFile = any(tracked == resolved);
        isFolder = any(startsWith(tracked, resolved + "/"));
        if ~isFile && ~isFolder
            reason = "no tracked file or folder";
            return
        end
    end

    if strlength(anchor) > 0 && endsWith(resolved, ".md", 'IgnoreCase', true)
        key = char(resolved);
        if ~isKey(anchors, key)
            anchors(key) = headingAnchors(fileread(fullfile(root, resolved)));
        end
        if ~any(anchors(key) == lower(anchor))
            reason = "no heading or anchor '" + anchor + "'";
        end
    end
end

function targets = linkTargets(line)
    % Inline links and images [text](target "title"), and reference
    % definitions [label]: target.
    inline = regexp(char(line), ...
        '!?\[[^\]]*\]\(\s*<?([^)\s>]+)>?(?:\s+"[^"]*")?\s*\)', 'tokens');
    reference = regexp(char(line), '^\s{0,3}\[[^\]]+\]:\s*<?([^\s>]+)>?', 'tokens');
    targets = [firstTokens(inline); firstTokens(reference)];
end

function text = stripCode(text)
    % Blank fenced blocks, keeping their line breaks so line numbers stay
    % correct, then drop inline code spans.
    text = string(strrep(text, sprintf('\r\n'), newline));
    text = regexprep(text, '(?m)^[ \t]*(```|~~~).*?^[ \t]*\1[^\n]*$', ...
        '${repmat(newline, 1, nnz($0 == newline))}');
    text = regexprep(text, '`[^`\n]*`', '');
end

function names = headingAnchors(text)
    % GitHub heading slugs: drop inline markup, lower case, keep letters,
    % digits, spaces, hyphens and underscores, turn spaces into hyphens and
    % suffix repeats with -1, -2, ...
    lines = splitlines(stripCode(text));
    names = strings(0, 1);
    % Keys carry a prefix because a heading can produce an empty slug.
    repeats = containers.Map('KeyType', 'char', 'ValueType', 'double');
    for line = lines(:).'
        heading = regexp(line, '^\s{0,3}#{1,6}\s+(.*?)\s*#*\s*$', 'tokens', 'once');
        if isempty(heading)
            continue
        end
        title = regexprep(heading{1}, '\[([^\]]*)\]\([^)]*\)', '$1');
        title = regexprep(title, '<[^>]+>', '');
        title = lower(char(title));
        keep = isstrprop(title, 'alphanum') | ismember(title, ' -_');
        slug = strrep(title(keep), ' ', '-');
        key = ['slug:' slug];
        if isKey(repeats, key)
            repeats(key) = repeats(key) + 1;
            names(end+1, 1) = string(slug) + "-" + repeats(key); %#ok<AGROW>
        else
            repeats(key) = 0;
            names(end+1, 1) = string(slug); %#ok<AGROW>
        end
    end
    explicit = regexp(char(text), '<a\s+(?:id|name)\s*=\s*"([^"]+)"', 'tokens');
    names = [names; lower(firstTokens(explicit))];
end

function values = firstTokens(tokens)
    % regexp 'tokens' output (a cell of 1-by-1 cells) as a string column.
    values = strings(numel(tokens), 1);
    for ii = 1:numel(tokens)
        values(ii) = tokens{ii}{1};
    end
end

function resolved = normalizePath(folder, linkPath)
    % Join a repository-relative folder and a relative link; missing when
    % the link climbs above the repository root.
    if startsWith(linkPath, "/")
        joined = extractAfter(linkPath, 1);
    else
        joined = string(folder) + "/" + linkPath;
    end
    segments = split(replace(joined, "\", "/"), "/");
    segments = segments(segments ~= "" & segments ~= ".");
    kept = strings(1, 0);
    for ii = 1:numel(segments)
        if segments(ii) == ".."
            if isempty(kept)
                resolved = missing;
                return
            end
            kept = kept(1:end-1);
        else
            kept = [kept, segments(ii)]; %#ok<AGROW>
        end
    end
    resolved = "";
    if ~isempty(kept)
        resolved = strjoin(kept, "/");
    end
end

function text = percentDecode(text)
    text = string(regexprep(char(text), '%([0-9A-Fa-f]{2})', '${char(hex2dec($1))}'));
end
