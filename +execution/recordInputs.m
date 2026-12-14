function inputs = recordInputs(session, area, opts)
% RECORDINPUTS Data fingerprints of one population, for execution.record.
%   INPUTS = execution.recordInputs(SESSION, AREA) returns
%   struct('population', extract.signature(SESSION, AREA)): ordered unit,
%   trial and group ids, bin width, and hashes of the counts and times.
%   SESSION is a normalized session (extract.fromNE); AREA is an area label
%   or "all" for every unit.
%
%   Name-value arguments add fingerprints for records that read them:
%     Events   - the behavioural events used; adds eventsHash
%     Metadata - the trial metadata used; adds metadataHash
%
%   Hashes are release-specific (see execution.recordStatus).
%
%   See also execution.record, extract.signature.
    arguments
        session (1,1) struct
        area (1,1) string
        opts.Events = []
        opts.Metadata = []
    end
    inputs = struct('population', extract.signature(session, area));
    if ~isempty(opts.Events)
        inputs.eventsHash = performance.hash(opts.Events);
    end
    if ~isempty(opts.Metadata)
        inputs.metadataHash = performance.hash(opts.Metadata);
    end
end
