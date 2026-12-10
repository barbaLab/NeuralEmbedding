function varargout = checkpointStore(action, directory, varargin)
% CHECKPOINTSTORE Incremental, verified matched-sampling artifacts.
%   [draws, audit] = checkpointStore('open', directory, out, resume)
%   checkpointStore('write', directory, draw, cacheKey)
%   checkpointStore('index', directory, completedCount, lastBatchIDs)
%   checkpointStore('summary', directory, out)
%
%   The manifest and draw grid are immutable. Each draw has a unique atomic
%   MAT file plus a digest sidecar. The index is only a bounded progress hint;
%   resume scans and verifies every draw. It never trusts a stale index.
    switch action
        case 'open'
            out = varargin{1};
            resume = varargin{2};
            manifestPath = fullfile(directory, 'manifest.mat');
            manifest = struct('schemaVersion', 1, 'CacheKey', out.CacheKey, 'sourceRevision', out.sourceRevision, ...
                'gridHash', performance.hash(out.drawGrid, FieldOrder="asGiven"), ...
                'parameters', out.parameters, ...
                'metricNames', out.metricNames, 'sourceDataHashes', out.sourceDataHashes);
            if isfile(manifestPath)
                assert(resume, 'metrics:Checkpoint', 'Incremental store already exists; set Resume=true.');
                saved = load(manifestPath, 'manifest');
                assert(saved.manifest.schemaVersion == 1 && saved.manifest.CacheKey == manifest.CacheKey && ...
                    saved.manifest.sourceRevision == manifest.sourceRevision && saved.manifest.gridHash == manifest.gridHash, ...
                    'metrics:Checkpoint', 'Changed data/configuration/source. Choose a new checkpoint directory.');
            else
                assert(~isfolder(directory), 'metrics:Checkpoint', ...
                    'Store exists without a valid immutable manifest.');
                mkdir(directory);
                mkdir(fullfile(directory, 'draws'));
                execution.writeAtomic(manifestPath, struct('manifest', manifest));
                execution.writeAtomic(fullfile(directory, 'draw_grid.mat'), struct('drawGrid', out.drawGrid));
            end
            draws = cell(height(out.drawGrid), 1);
            valid = false(size(draws));
            reason = strings(size(draws));
            for id = 1:numel(draws)
                [draws{id}, valid(id), reason(id)] = readDraw(directory, id, out.CacheKey);
                if ~valid(id)
                    quarantine(directory, id);
                end
            end
            varargout = {draws, table((1:numel(draws))', valid, reason, 'VariableNames', {'DrawID', ...
                'Verified', 'Reason'})};
        case 'write'
            draw = varargin{1};
            key = varargin{2};
            id = draw.DrawID;
            [~, valid] = readDraw(directory, id, key);
            assert(~valid, 'metrics:LockedOutput', 'Completed draw must not be overwritten.');
            [path, sidecar] = paths(directory, id);
            hash = execution.writeAtomic(path, struct('draw', draw, 'CacheKey', key));
            execution.writeAtomic(sidecar, struct('DrawID', id, 'CacheKey', key, 'sha256', hash));
        case 'index'
            % Constant-sized metadata avoids repeatedly copying the growing draws.
            index = struct('completedCount', varargin{1}, 'lastBatchIDs', varargin{2}, ...
                'updatedUTC', char(datetime('now', 'TimeZone', 'UTC')), 'authoritative', false);
            execution.writeAtomic(fullfile(directory, 'index.mat'), struct('index', index), true);
        case 'summary'
            out = varargin{1};
            execution.writeAtomic(fullfile(directory, 'summary.mat'), struct('summary', out.summary, ...
                'counts', out.counts), true);
            writetable(out.summary, fullfile(directory, 'summary.csv'));
        otherwise
            error('metrics:Checkpoint', 'Unknown store action.');
    end
end
function [draw, valid, reason] = readDraw(directory, id, key)
    draw = [];
    valid = false;
    reason = "missing";
    [path, sidecar] = paths(directory, id);
    if ~isfile(path) || ~isfile(sidecar)
        return
    end
    try
        meta = jsondecode(fileread(sidecar));
        assert(meta.DrawID == id && strcmp(meta.CacheKey, key), 'metrics:Checkpoint', 'Identity mismatch.');
        assert(strcmp(meta.sha256, performance.fileHash(path)), 'metrics:Checkpoint', 'Artifact digest mismatch.');
        saved = load(path, 'draw', 'CacheKey');
        assert(saved.CacheKey == key && saved.draw.DrawID == id && isfield(saved.draw, 'summary') && ...
            isfield(saved.draw, 'trialManifests') && isfield(saved.draw, ...
                'status'), 'metrics:Checkpoint', 'Draw schema mismatch.');
        draw = saved.draw;
        valid = true;
        reason = "verified";
    catch ex
        reason = string(ex.message);
    end
end
function [path, sidecar] = paths(directory, id)
    name = sprintf('draw_%06d', id);
    path = fullfile(directory, 'draws', [name '.mat']);
    sidecar = fullfile(directory, 'draws', [name '.json']);
end
function quarantine(directory, id)
    [path, sidecar] = paths(directory, id);
    for file = {path, sidecar}
        if isfile(file{1})
            parent = fileparts(file{1});
            [~, suffix] = fileparts(tempname(parent));
            target = [file{1} '.invalid_' suffix];
            assert(strcmp(fileparts(target), parent), 'metrics:Path', 'Invalid recovery path.');
            [ok, message] = movefile(file{1}, target);
            assert(ok, 'metrics:Checkpoint', '%s', message);
        end
    end
end
