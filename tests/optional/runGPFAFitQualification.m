function report = runGPFAFitQualification(outputDir, realSource, options)
% RUNGPFAFITQUALIFICATION Bounded workstation-only numerical acceptance study.
%   Fresh fits at explicit budgets, never relabel an old diagnostic fit.
%   Synthetic objects are public; real-data objects stay in .gpfa-dev.
%   Failure is retained and thrown after every requested case is recorded.
    arguments
        outputDir (1,1) string
        realSource (1,1) string
        options.RequireCUDA (1,1) logical = false
        options.Budgets (1,:) double {mustBeFinite, mustBeInteger, mustBePositive} = [500 1500]
        options.GPUDevice (1,1) double {mustBeFinite, mustBeInteger, mustBeNonnegative} = 0
    end
    root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    oldPath = path;
    pathCleanup = onCleanup(@()path(oldPath)); %#ok<NASGU>
    addpath(fullfile(root, 'tests', 'fixtures'));
    assert(~isfolder(outputDir) && ~isfile(outputDir), ...
        'validation:Output', 'Use a new qualification directory.');
    assert(issorted(options.Budgets) && numel(unique(options.Budgets)) == numel(options.Budgets), ...
        'validation:Budget', 'Budgets must be nonempty, increasing and distinct.');
    assert(~isempty(options.Budgets), 'validation:Budget', 'At least one budget is required.');
    assert(isfile(realSource), 'validation:RealSource', 'Real-data source file is missing.');
    [synthetic, truth, p] = gpfaBackendFixture();
    source = load(realSource, 'NE_');
    assert(isfield(source, 'NE_') && ~isempty(source.NE_), ...
        'validation:RealSource', 'Real-data source must contain a nonempty NE_ array.');
    real = extract.fromNE(source.NE_(1), struct('binWidthMs', 20));
    trialIdx = 1:min(6,numel(real.counts));
    assert(~isempty(trialIdx) && all(cellfun(@(x)size(x,2)>=50, real.counts(trialIdx))), ...
        'validation:RealSubset', 'Every selected real-data trial must contain at least 50 bins.');
    selected = cellfun(@(x)x(:,1:50), real.counts(trialIdx), 'UniformOutput', false);
    active = find(var(cat(2,selected{:}),1,2)>0);
    assert(numel(active)>p.dimension, 'validation:RealSubset', ...
        'The real-data subset needs more nonconstant units than the requested latent dimension.');
    unitIdx = active(1:min(18,numel(active)));
    realCounts = cellfun(@(x)x(unitIdx,:), selected, 'UniformOutput', false);
    datasets = {synthetic, realCounts};
    datasetTimes = {(0:size(synthetic{1},2)-1)'*p.binWidthMs/1000, ...
        cellfun(@(t)t(1:50), real.time(trialIdx), 'UniformOutput', false)};
    datasetNames = ["synthetic", "real-subset"];
    methods = ["GPFA", "GPFA_BLOCKINV", "GPFA_MGPLVM", "GPFA_FREQUENCY"];
    if options.RequireCUDA, methods(end+1) = "GPFA_MGPLVM"; end
    mkdir(outputDir);
    [resolved, outputInfo] = fileattrib(outputDir);
    assert(resolved, 'validation:Output', 'Cannot resolve the qualification directory.');
    outputDir = string(outputInfo.Name);
    privateParent = fullfile(root, '.gpfa-dev');
    if ~isfolder(privateParent), mkdir(privateParent); end
    privateDir = string(tempname(privateParent))+"-fit-qualification";
    mkdir(privateDir);
    % Typed empty arrays preserve the field schema on the first indexed append.
    recordTemplate = struct('dataset', "", 'method', "", 'device', "", ...
        'budget', NaN, 'wallSeconds', NaN, 'accepted', false, 'metricValid', false, ...
        'metricStatus', "not_run", 'reason', "", 'minimumCanonicalCorrelation', NaN, ...
        'error', "", 'artifact', "");
    caseTemplate = struct('dataset', "", 'method', "", 'device', "", 'accepted', false);
    report = struct('status', 'running', 'options', options, ...
        'records', {repmat(recordTemplate,0,1)}, 'cases', {repmat(caseTemplate,0,1)}, ...
        'privateDirectory', privateDir, ...
        'scope', 'Numerical fit acceptance on one synthetic fixture and one small real-data subset; not biological validation');
    writeReport();
    for dataset = 1:2
        D = datasets{dataset};
        p.transform = 'none';
        if dataset == 2, p.transform = 'sqrt'; end
        for methodIndex = 1:numel(methods)
            p.gpfaBackend.device = 'cpu';
            if methodIndex > 4, p.gpfaBackend.device = char("cuda:"+options.GPUDevice); end
            accepted = false;
            for budget = options.Budgets
                p.maxIterations = budget;
                row = recordTemplate;
                row.dataset = datasetNames(dataset);
                row.method = methods(methodIndex);
                row.device = string(p.gpfaBackend.device);
                row.budget = budget;
                timer = tic;
                try
                    [model, inferred] = embedding.fit(D, methods(methodIndex), p);
                    row.wallSeconds = toc(timer);
                    name = datasetNames(dataset)+"-"+methods(methodIndex)+"-"+replace(row.device,':','-')+"-"+budget+".mat";
                    destination = outputDir;
                    if dataset == 2, destination = privateDir; end
                    row.artifact = fullfile(destination,name);
                    save(row.artifact, 'model', 'inferred', 'p', '-v7');
                    gate = embedding.fitAcceptance(model);
                    row.accepted = gate.accepted;
                    row.reason = gate.reason;
                    meta = struct('AnimalID', "qualification", 'SessionID', datasetNames(dataset), ...
                        'Phase', "NA", 'Area', "population", 'ConditionID', "task", ...
                        'TrialID', "t"+(1:numel(D))');
                    time = datasetTimes{dataset};
                    metric = metrics.evaluate(metrics.fromEmbedding(model,inferred,D,time,meta), 'trajectoryLength');
                    row.metricValid = metric.valid;
                    row.metricStatus = metric.status;
                    save(row.artifact, 'metric', '-append');
                    if gate.accepted
                        assert(metric.valid, 'validation:Metric', ...
                            'Accepted fit returned an invalid trajectory metric: %s.', metric.status);
                    else
                        assert(~metric.valid && metric.status == "fitRejected" && isnan(metric.value), ...
                            'validation:FitGate', 'Rejected model produced a metric.');
                    end
                    if dataset == 1
                        z = cat(2,inferred.latent{:}); target = cat(2,truth{:});
                        assert(isequal(size(z),size(target)) && isreal(z) && all(isfinite(z),'all'), ...
                            'validation:Recovery', 'Synthetic latent dimensions or values are invalid.');
                        latentBasis = orth((z-mean(z,2))');
                        truthBasis = orth((target-mean(target,2))');
                        assert(size(latentBasis,2)==p.dimension && size(truthBasis,2)==p.dimension, ...
                            'validation:Recovery', 'Synthetic latent or truth subspace lost a requested dimension.');
                        row.minimumCanonicalCorrelation = min(svd(latentBasis'*truthBasis));
                        assert(row.minimumCanonicalCorrelation > .8, 'validation:Recovery', 'Synthetic recovery failed.');
                    end
                    accepted = gate.accepted && metric.valid;
                catch ex
                    % Keep fit-only timing comparable when a later check fails.
                    if isnan(row.wallSeconds), row.wallSeconds = toc(timer); end
                    row.error = string(getReport(ex, 'extended', 'hyperlinks', 'off'));
                    % Contract/recovery errors are failures even if the fit gate passed.
                    accepted = false;
                end
                report.records(end+1,1) = row;
                writeReport();
                if accepted || strlength(row.error)>0, break; end
            end
            caseRow = caseTemplate;
            caseRow.dataset = datasetNames(dataset);
            caseRow.method = methods(methodIndex);
            caseRow.device = string(p.gpfaBackend.device);
            caseRow.accepted = accepted;
            report.cases(end+1,1) = caseRow;
            writeReport();
        end
    end
    report.status = 'failed';
    if all([report.cases.accepted]), report.status = 'passed'; end
    writeReport();
    assert(strcmp(report.status, 'passed'), 'validation:FitQualification', ...
        'A requested fit was not accepted within the explicit budgets. Preserve qualification.json and model diagnostics.');

    function writeReport()
        execution.writeAtomic(fullfile(outputDir,'qualification.json'), report, true);
    end
end
