function report = runGPFAFitQualification(outputDir, realSource, options)
% RUNGPFAFITQUALIFICATION Bounded workstation-only numerical acceptance study.
%   Fresh fits at explicit budgets, never relabel an old diagnostic fit.
%   Synthetic objects are public; real-data objects stay in .gpfa-dev.
%   Failure is retained and thrown after every requested case is recorded.
    arguments
        outputDir (1,1) string
        realSource (1,1) string
        options.RequireCUDA (1,1) logical = false
        options.Budgets (1,:) double {mustBeInteger, mustBePositive} = [500 1500]
        options.GPUDevice (1,1) double {mustBeInteger, mustBeNonnegative} = 0
    end
    root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    addpath(fullfile(root, 'tests', 'fixtures'));
    assert(~isfolder(outputDir), 'validation:Output', 'Use a new qualification directory.');
    assert(issorted(options.Budgets) && numel(unique(options.Budgets)) == numel(options.Budgets), ...
        'validation:Budget', 'Budgets must be nonempty, increasing and distinct.');
    assert(~isempty(options.Budgets), 'validation:Budget', 'At least one budget is required.');
    mkdir(outputDir);
    privateParent = fullfile(root, '.gpfa-dev');
    if ~isfolder(privateParent), mkdir(privateParent); end
    privateDir = string(tempname(privateParent))+"-fit-qualification";
    mkdir(privateDir);
    [synthetic, truth, p] = gpfaBackendFixture();
    source = load(realSource, 'NE_');
    real = extract.fromNE(source.NE_(1), struct('binWidthMs', 20));
    selected = cellfun(@(x)x(:,1:50), real.counts(1:min(6,numel(real.counts))), 'UniformOutput', false);
    active = find(var(cat(2,selected{:}),1,2)>0);
    unitIdx = active(1:min(18,numel(active)));
    realCounts = cellfun(@(x)x(unitIdx,:), selected, 'UniformOutput', false);
    datasets = {synthetic, realCounts};
    datasetNames = ["synthetic", "real-subset"];
    methods = ["GPFA", "GPFA_BLOCKINV", "GPFA_MGPLVM", "GPFA_FREQUENCY"];
    if options.RequireCUDA, methods(end+1) = "GPFA_MGPLVM"; end
    report = struct('status', 'running', 'options', options, 'records', struct([]), ...
        'cases', struct([]), 'privateDirectory', privateDir, ...
        'scope', 'Numerical fit acceptance on one synthetic fixture and one small real-data subset; not biological validation');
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
                row = struct('dataset', datasetNames(dataset), 'method', methods(methodIndex), ...
                    'device', string(p.gpfaBackend.device), 'budget', budget, 'wallSeconds', NaN, ...
                    'accepted', false, 'metricValid', false, 'metricStatus', "not_run", ...
                    'reason', "", 'minimumCanonicalCorrelation', NaN, 'error', "", 'artifact', "");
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
                    time = (0:size(D{1},2)-1)'*p.binWidthMs/1000;
                    metric = metrics.evaluate(metrics.fromEmbedding(model,inferred,D,time,meta), 'trajectoryLength');
                    row.metricValid = metric.valid;
                    row.metricStatus = metric.status;
                    assert(metric.valid == gate.accepted, 'validation:FitGate', 'Metric bypassed fit acceptance.');
                    if ~gate.accepted
                        assert(metric.status == "fitRejected" && isnan(metric.value), ...
                            'validation:FitGate', 'Rejected model produced a metric.');
                    end
                    if dataset == 1
                        z = cat(2,inferred.latent{:}); target = cat(2,truth{:});
                        row.minimumCanonicalCorrelation = min(svd(orth((z-mean(z,2))')'*orth((target-mean(target,2))')));
                        assert(row.minimumCanonicalCorrelation > .8, 'validation:Recovery', 'Synthetic recovery failed.');
                    end
                    save(row.artifact, 'metric', '-append');
                    accepted = gate.accepted && metric.valid;
                catch ex
                    row.wallSeconds = toc(timer);
                    row.error = string(getReport(ex, 'extended', 'hyperlinks', 'off'));
                    % Contract/recovery errors are failures even if the fit gate passed.
                    accepted = false;
                end
                report.records(end+1) = row;
                writeReport();
                if accepted || strlength(row.error)>0, break; end
            end
            report.cases(end+1) = struct('dataset', datasetNames(dataset), 'method', methods(methodIndex), ...
                'device', string(p.gpfaBackend.device), 'accepted', accepted);
            writeReport();
        end
    end
    report.status = 'failed';
    if all([report.cases.accepted]), report.status = 'passed'; end
    writeReport();
    assert(strcmp(report.status, 'passed'), 'validation:FitQualification', ...
        'A requested fit was not accepted within the explicit budgets. Preserve qualification.json and model diagnostics.');

    function writeReport()
        fid = fopen(fullfile(outputDir,'qualification.json'),'w');
        cleanup = onCleanup(@()fclose(fid)); %#ok<NASGU>
        fprintf(fid,'%s\n',jsonencode(report,'PrettyPrint',true));
    end
end
