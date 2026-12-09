function run = fitGPFABatch(jobs, executionOptions)
% FITGPFABATCH Fit independent sessions/populations using bounded process workers.
%   JOBS is a struct array: id (unique session/population label), counts
%   (units-by-bins trial cells), method and fitOptions. Models and training
%   inference are returned as run.records{k}.value.model / .inferred.
%   metadata is optional and must contain values, not handles/functions.
%
%   EXECUTIONOPTIONS uses execution.options(p, "gpfa"). Choose ExecutionMode='cohort'
%   for processes; supply PythonExecutable for BlockInverse or mGPLVM. GPU
%   admission defaults to one fit per GPU; MaxFitsPerGPU>1 permits sharing.
%   CheckpointDirectory writes resumable, source/input-bound task records.
%   This fits supplied data; it performs no sampling, CV or biological tests.
    if nargin < 2, executionOptions = struct(); end
    assert(isstruct(jobs) && ~isempty(jobs) && all(isfield(jobs, ...
        {'id', 'counts', 'method', 'fitOptions'})), 'embedding:GPFABatch', ...
        'Jobs require id, counts, method and fitOptions.');
    tasks = repmat(struct('id', "", 'kind', 'fit', 'method', "", 'counts', [], ...
        'fitOptions', struct(), 'parameters', struct()), numel(jobs), 1);
    for k = 1:numel(jobs)
        tasks(k).id = string(jobs(k).id);
        assert(isscalar(tasks(k).id), 'embedding:GPFABatch', 'Each job id must be scalar.');
        tasks(k).method = string(jobs(k).method);
        tasks(k).counts = jobs(k).counts;
        tasks(k).fitOptions = jobs(k).fitOptions;
        if isfield(jobs, 'metadata'), tasks(k).parameters = struct('metadata', jobs(k).metadata); end
    end
    run = execution.runGPFATasks(tasks, executionOptions);
    run.metadata = cell(numel(jobs), 1);
    for k = 1:numel(jobs)
        if isfield(jobs, 'metadata'), run.metadata{k} = jobs(k).metadata; end
    end
end
