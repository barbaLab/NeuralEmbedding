function download = pythonDownload(minor, platform, html)
% PYTHONDOWNLOAD Select the newest published installer for a compatible minor.
%   Security-only branches can have newer source releases than binaries.
    arguments
        minor (1,1) string
        platform (1,1) string {mustBeMember(platform, ["windows", "macos", "source"])}
        html (1,1) string = ""
    end
    assert(ismember(minor, ["3.11", "3.12", "3.13"]), 'installation:PythonVersion', ...
        'No qualified GPFA dependency stack is registered for Python %s.', minor);
    if platform == "source"
        index = "https://www.python.org/ftp/python/";
    else
        index = "https://www.python.org/downloads/"+platform+"/";
    end
    if strlength(html) == 0
        html = string(webread(index, weboptions('ContentType', 'text', 'Timeout', 60)));
    end
    series = regexptranslate('escape', char(minor));
    if platform == "windows"
        expression = ['https://www\.python\.org/ftp/python/(' series '\.(\d+))/python-\1-amd64\.exe'];
    elseif platform == "macos"
        expression = ['https://www\.python\.org/ftp/python/(' series '\.(\d+))/python-\1-macos[^"<>\s/]*\.pkg'];
    else
        expression = ['href="(' series '\.(\d+))/"'];
    end
    [urls, tokens] = regexp(char(html), expression, 'match', 'tokens');
    assert(~isempty(tokens), 'installation:PythonDownload', ...
        'No official %s download found for Python %s at %s.', platform, minor, index);
    patches = cellfun(@(value)str2double(regexp(value{1}, '\d+$', 'match', 'once')), tokens);
    [~, selected] = max(patches);
    selectedVersion = string(tokens{selected}{1});
    url = string(urls{selected});
    if platform == "source"
        url = "https://www.python.org/ftp/python/"+selectedVersion+"/Python-"+selectedVersion+".tgz";
    end
    [~, filename, extension] = fileparts(url);
    download = struct('version', selectedVersion, 'url', url, 'filename', filename+extension, 'index', index);
end
