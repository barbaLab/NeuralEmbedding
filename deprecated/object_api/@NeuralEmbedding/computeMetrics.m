function [flag,valid] = computeMetrics(obj,type,varargin)
    % Compute neural embedding quality metrics
    % 
    % This function is a part of NeuralEmbedding toolbox. It computes various
    % quality metrics for neural embeddings. The metrics are computed on the
    % smoothed data and the results are stored in the Metrics property of the
    % NeuralEmbedding object. The metrics are computed only once and then
    % stored in the NeuralEmbedding object. If the metrics are requested again,
    % the stored results are returned instead of recomputing them.
    % 

    valid=false;
    registered=metrics.registry();
    if any(strcmpi(type,[registered.name]))
        in=obj.metricInput();
        flag=metrics.evaluate(in,type,varargin{:}); valid=flag.valid;
        keys=strings(size(obj.MetricResults));
        for k=1:numel(keys), keys(k)=string(obj.MetricResults{k}.CacheKey); end
        ix=find(keys==flag.CacheKey,1);
        if isempty(ix), obj.MetricResults{end+1}=flag; else, obj.MetricResults{ix}=flag; end
        return;
    end
    assert(isempty(varargin),'metrics:LegacyOptions','Legacy metric calls do not accept canonical options.');
    flag = true;

    switch deblank(type)
        case {'arclength','Arclength','arc','Arc','ArcLength','length','Length','len','Len'}
            type = "Arclength";
            parNames = [""];

        case {'Alignment','alignment','align','Align'}
            type = "Alignment";
            parNames = [""];

        case {'DPrime','dprime','dPrime','d_prime','d-prime'}
            type = "DPrime";
            parNames = ["baseline_idx","signal_idx"];
        otherwise
            error("Specific metric not found.")
    end

    % compute metrics
    try
        fprintf(1,"\nComputing legacy %s for %s.%s",type,obj.Animal,obj.Session);
        pars = obj.assignMPars(parNames,type);
        M = ...
            metrics.(type)(obj.E,pars);
    catch er
        flag = false;
        return;
    end

    % Common operations on all metrics
    Mstr = obj.initMstruct(M,type);

    if isempty(obj.M)
        obj.M_ = Mstr;
    elseif obj.appendM
        obj.M = [obj.M_ Mstr];
    else
        idx = [obj.M_.type] == Mstr.type & ...
            [obj.M_.condition] == Mstr.condition & ...
            [obj.M_.Area] == Mstr.Area & ...
            [obj.M_.date] < Mstr.date;
        if any(idx)
            obj.M_(idx) = Mstr;
        else
            obj.M_ = [obj.M_ Mstr];
        end
    end
    valid=flag;

end

