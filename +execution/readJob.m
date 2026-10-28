function [record, status, valid, reason] = readJob(job, outDir)
% READJOB Verify identity, source, schema and artifact digest before trusting output.
    record = [];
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
        s = load(path, 'record', 'jobIdentity');
        record = s.record;
        assert(isequaln(s.jobIdentity, job), 'execution:Identity', 'Stored job identity differs.');
        required = {'animal', 'session', 'phase', 'area', 'models', 'validation', 'parallelAnalysis', ...
            'participationRatio', 'error'};
        assert(isstruct(record) && isscalar(record) && all(isfield(record, required)), ...
            'execution:Schema', 'Invalid scientific record.');
        for pair = {'animal', 'Animal';'session', 'Session';'phase', 'Phase';'area', 'Area'}'
            assert(strcmp(string(record.(pair{1})), string(job.(pair{2}))), ...
                'execution:Identity', 'Scientific record metadata differs from its planned job.');
        end
        assert(ismember(status.Status, {'complete', 'failed', 'skipped'}), 'execution:Status', ...
            'Incomplete artifact.');
        valid = true;
        reason = 'verified';
    catch ex
        reason = ex.message;
        record = [];
    end
end
