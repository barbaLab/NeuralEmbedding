function entries = validationFor(obj, area, varargin)
% VALIDATIONFOR Retrieve stored CV history by area and optionally method.
%   ENTRIES = OBJ.VALIDATIONFOR(AREA, 'Method', METHOD, 'IncludeStale', TF)
%   returns full result records without modifying or rerunning them.
    p = inputParser;
    p.addParameter('Method', "");
    p.addParameter('IncludeStale', false);
    p.parse(varargin{:});
    area = string(area);
    method = upper(string(p.Results.Method));
    entries = {};
    for kk = 1:numel(obj.ValidationHistory_)
        e = obj.ValidationHistory_{kk};
        if strlength(area) > 0 && e.area ~= area
            continue;
        end
        if ~p.Results.IncludeStale && e.status == "stale"
            continue;
        end
        if strlength(method) > 0 && ~any(upper(string(e.validation.methods)) == method)
            continue;
        end
        entries{end+1, 1} = e; %#ok<AGROW>
    end
end
