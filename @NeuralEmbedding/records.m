function [list, status] = records(obj, filter)
% RECORDS Stored result records, filtered, with their status computed now.
%   [LIST, STATUS] = ne.records(Kind=K, Area=A, Method=M, Status=S) returns
%   the stored execution.record structs (cell column) that match every
%   filter given, and their status: "current", "stale" or "unverifiable"
%   (execution.recordStatus). Filters accept string arrays; omitted filters
%   match everything.
%
%   Status reads the data, not the setters: each record's fingerprints are
%   recomputed from D, RawTime, ids and area labels (extract.fromNE at the
%   record's bin width and selection), plus Events and Meta for records
%   that fingerprinted them. A selection the data can no longer provide
%   makes the record stale. A parent that is not stored is not considered.
%   Fingerprints are shared between records within one call, not cached
%   across calls.
%
%   See also execution.record, execution.recordStatus, NeuralEmbedding/addRecords.
    arguments
        obj (1,1) NeuralEmbedding
        filter.Kind string = strings(1, 0)
        filter.Area string = strings(1, 0)
        filter.Method string = strings(1, 0)
        filter.Status string = strings(1, 0)
    end
    stored = obj.Records_(:);
    ids = string(cellfun(@(r)r.id, stored, 'UniformOutput', false));
    cache = containers.Map('KeyType', 'char', 'ValueType', 'any');
    known = containers.Map('KeyType', 'char', 'ValueType', 'any');
    status = strings(numel(stored), 1);
    for k = 1:numel(stored)
        status(k) = statusOf(k);
    end
    keep = true(numel(stored), 1);
    for k = 1:numel(stored)
        rec = stored{k};  % not "r": nested functions below share parent variables
        method = "";
        if isfield(rec.options, 'method')
            method = string(rec.options.method);
        end
        keep(k) = matches(filter.Kind, rec.kind) && matches(filter.Area, rec.area) && ...
            matches(filter.Method, method) && matches(filter.Status, status(k));
    end
    list = stored(keep);
    status = status(keep);

    function s = statusOf(k)
        id = char(ids(k));
        if isKey(known, id)
            s = known(id);
            return;
        end
        known(id) = "current";  % guards against a parent cycle
        r = stored{k};
        parents = strings(1, 0);
        for pid = r.parents
            j = find(ids == pid, 1);
            if ~isempty(j)
                parents(end+1) = statusOf(j); %#ok<AGROW>
            end
        end
        s = execution.recordStatus(r, currentInputs(r), parents);
        known(id) = s;
    end

    function current = currentInputs(r)
        if ~isfield(r.inputs, 'population')
            current = r.inputs;  % nothing to recompute; status follows environment and parents
            return;
        end
        p = struct('binWidthMs', r.inputs.population.binWidthMs);
        for f = ["window", "conditions"]
            if isfield(r.selection, f)
                p.(f) = r.selection.(f);
            end
        end
        args = {};
        if isfield(r.inputs, 'eventsHash')
            args = [args, {'Events', obj.Events}];
        end
        if isfield(r.inputs, 'metadataHash')
            args = [args, {'Metadata', obj.Meta}];
        end
        key = char(strjoin([string(r.area), string(performance.hash({p, fieldnames(r.inputs)}))], "|"));
        if isKey(cache, key)
            current = cache(key);
            return;
        end
        try
            current = execution.recordInputs(extract.fromNE(obj, p), r.area, args{:});
        catch
            current = struct();  % the data no longer provide this selection
        end
        cache(key) = current;
    end
end

function tf = matches(allowed, value)
    tf = isempty(allowed) || any(allowed == string(value));
end
