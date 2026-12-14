function [records, status, valid, reason, jobError] = readJob(job, outDir)
% READJOB Verify identity, source, schema and artifact digest before trusting output.
%   [RECORDS, STATUS, VALID, REASON, JOBERROR] = execution.readJob(JOB, OUTDIR)
%   returns the job's execution.record structs (cell column) and its error
%   text when the artifact verifies; otherwise RECORDS is empty and REASON
%   says why.
    records = {};
    jobError = "";
    status = [];
    valid = false;
    reason = 'missing';
    path = fullfile(outDir, job.RelativeArtifactPath);
    sidecar = fullfile(fileparts(path), 'status.json');
    if ~isfile(path) || ~isfile(sidecar)
        return
    end
    try
        status = jsondecode(fileread(sidecar));
        for f = ["JobID", "InputHash", "SourceHash", "ConfigHash"]
            assert(strcmp(string(status.(f)), string(job.(f))), 'execution:Identity', '%s mismatch.', f);
        end
        assert(strcmp(status.ArtifactHash, performance.fileHash(path)), 'execution:Corrupt', ...
            'Artifact digest mismatch.');
        s = load(path, 'records', 'error', 'jobIdentity');
        assert(isequaln(s.jobIdentity, job), 'execution:Identity', 'Stored job identity differs.');
        assert(iscell(s.records), 'execution:Schema', 'Invalid record list.');
        required = {'schemaVersion', 'id', 'kind', 'animal', 'session', 'area', 'inputs', 'payload'};
        for k = 1:numel(s.records)
            r = s.records{k};
            assert(isstruct(r) && isscalar(r) && all(isfield(r, required)), ...
                'execution:Schema', 'Invalid scientific record.');
            for pair = {'animal', 'Animal';'session', 'Session';'area', 'Area'}'
                assert(strcmp(string(r.(pair{1})), string(job.(pair{2}))), ...
                    'execution:Identity', 'Scientific record metadata differs from its planned job.');
            end
        end
        records = s.records;
        jobError = string(s.error);
        assert(ismember(status.Status, {'complete', 'failed', 'skipped'}), 'execution:Status', ...
            'Incomplete artifact.');
        valid = true;
        reason = 'verified';
    catch ex
        reason = ex.message;
        records = {};
    end
end
