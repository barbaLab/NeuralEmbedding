function r = record(kind, payload, opts)
% RECORD Build one immutable result record (NE-SPEC-005, section 2).
%   R = execution.record(KIND, PAYLOAD, Name=Value) returns a scalar struct
%   with the fields schemaVersion, id, kind, animal, session, area, inputs,
%   selection, options, optionsHash, parents, seed, source, environment,
%   createdUTC, origin and payload. PAYLOAD is stored unchanged.
%
%   KIND is "cv", "model", "quality", "cvGate", "metric", "epoch" or
%   "taskStructure". Name-value arguments:
%     Animal, Session, Area - identity of the population ("" if none)
%     Inputs    - data fingerprints, from execution.recordInputs
%     Selection - the explicit sample (conditions, window or epoch, trial ids)
%     Options   - the fully resolved options of the computation
%     Parents   - ids of the records this one used
%     Seed      - the seed passed to the computation ([] if none)
%     Origin    - "computed" (default), "imported" or "run:<runId>"
%     Source    - struct('revision', ..., 'manifestHash', ...); computed from
%                 the repository when omitted (execution.source)
%
%   The id is performance.hash of kind, inputs, optionsHash, parents, seed and
%   source.revision, so recomputing the same thing gives the same id;
%   createdUTC and origin do not enter it. A record carries no status: use
%   execution.recordStatus when reading it.
%
%   See also execution.recordInputs, execution.recordStatus.
    arguments
        kind (1,1) string {mustBeMember(kind, ["cv", "model", "quality", "cvGate", "metric", "epoch", "taskStructure"])}
        payload
        opts.Animal (1,1) string = ""
        opts.Session (1,1) string = ""
        opts.Area (1,1) string = ""
        opts.Inputs (1,1) struct = struct()
        opts.Selection (1,1) struct = struct()
        opts.Options (1,1) struct = struct()
        opts.Parents string = strings(1, 0)
        opts.Seed double = []
        opts.Origin (1,1) string = "computed"
        opts.Source struct = struct([])
    end
    assert(ismember(opts.Origin, ["computed", "imported"]) || startsWith(opts.Origin, "run:"), ...
        'execution:RecordOrigin', 'Origin is "computed", "imported" or "run:<runId>".');
    source = opts.Source;
    if isempty(source)
        source = struct('revision', performance.sourceRevision(), ...
            'manifestHash', performance.hash(execution.source(struct())));
    end
    assert(isscalar(source) && all(isfield(source, {'revision', 'manifestHash'})), ...
        'execution:RecordSource', 'Source needs the fields revision and manifestHash.');
    parents = reshape(opts.Parents, 1, []);
    optionsHash = performance.hash(opts.Options);
    id = performance.hash({kind, opts.Inputs, optionsHash, parents, opts.Seed, source.revision});
    r = struct('schemaVersion', 1, 'id', id, 'kind', kind, ...
        'animal', opts.Animal, 'session', opts.Session, 'area', opts.Area, ...
        'inputs', opts.Inputs, 'selection', opts.Selection, 'options', opts.Options, ...
        'optionsHash', optionsHash, 'parents', parents, 'seed', opts.Seed, ...
        'source', source, 'environment', execution.internal.environment(), ...
        'createdUTC', string(datetime('now', 'TimeZone', 'UTC', 'Format', 'yyyy-MM-dd''T''HH:mm:ss.SSS''Z''')), ...
        'origin', opts.Origin, 'payload', {payload});
end
