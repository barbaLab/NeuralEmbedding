function [E,W,VarExplained] = findEmbedding(obj,type, projectOnly)
% This function computes the embedding of the data using the specified
% algorithm. Supported algorithms are PCA, GPFA, CCA, UMAP, t-SNE, and
% Identity. If the algorithm is not recognized, it throws an error.
%
% The function takes as input the data to be embedded, the type of
% embedding to be used, and the parameters for the embedding algorithm.
%
% The output is the embedded data, the projection matrix, and the
% explained variance ratio.

% flag keeps track of whether the algorithm succeeded or not
flag = true;

if nargin<3
    projectOnly = false;
end

% Count-based PCA/FA/GPFA path. All fitted parameters are retained.
if any(strcmpi(type,{'PCA','SmoothPCA','FA','GPFA'}))
    if strcmpi(type,'SmoothPCA'), type='PCA'; end
    type=upper(string(type));
    assert(obj.postkern==0,'embedding:PostSmoothing','Post-smoothing is disabled for quantitative embeddings.');
    masks=obj.tMask(obj.cMask);
    for j=1:numel(masks)
        ix=find(masks{j});
        assert(numel(ix)>=2 && all(diff(ix)==1),'embedding:TimeMask','Use a contiguous interval per trial.');
    end
    D=obj.P; areaMasks=obj.aMask; slots=find(ismember(obj.UArea,obj.aMask_));
    E=cell(size(D)); W=cell(1,size(D,2)); VarExplained=cell(size(W));
    for j=1:size(D,2)
        if projectOnly
            model=obj.Models_{slots(j)};
            assert(~isempty(model) && model.method==type,'embedding:Model','No compatible fitted model.');
            assert(abs(model.options.binWidthMs-obj.BinWidth)<1e-8,'embedding:BinWidth','Refit after changing bin width.');
        else
            p=obj.FitOptions; p.dimension=obj.NumPC; p.binWidthMs=obj.BinWidth;
            p.transform='none'; if obj.useSqrt, p.transform='sqrt'; end
            p.standardize=obj.zscore; p.smoothWidthMs=0;
            if type=="PCA", p.smoothWidthMs=obj.PreKern; end
            p.minRateHz=obj.FRateLim; p.minActiveTrialFraction=obj.acceptanceRatio;
            p.unitIds=obj.UnitIds(areaMasks(:,j));
            model=embedding.fit(D(:,j),type,p);
            trialIDs="row"+string(find(obj.cMask));
            if isfield(obj.Meta,'MetricMetadata') && isfield(obj.Meta.MetricMetadata,'TrialID')
                ids=string(obj.Meta.MetricMetadata.TrialID);
                assert(numel(ids)==obj.nTrial,'metrics:IDs','MetricMetadata.TrialID must describe every object trial.');
                trialIDs=ids(obj.cMask);
            end
            model.trainingTrialIDs=trialIDs(:);
            obj.Models_{slots(j)}=model;
        end
        inferenceD=D(:,j);
        if obj.Reproject
            inferenceD=cellfun(@(x)x(areaMasks(:,j),:),obj.P_(obj.cMask),'UniformOutput',false);
        end
        result=embedding.infer(model,inferenceD,[],obj.UnitIds(areaMasks(:,j)));
        E(:,j)=result.latent;
        weights=zeros(model.options.dimension,sum(areaMasks(:,j)));
        weights(:,model.unitMask)=model.orthLoadings';
        W{j}=weights;
        obj.W_{slots(j)}=weights; obj.Winv_{slots(j)}=weights';
        obj.E_(obj.cMask,slots(j))=result.latent;
        VarExplained{j}=model.cumulativeVariance;
    end
    obj.currentEmbeddingMethod=type;
    return;
end

% switch through the different algorithms
switch deblank(type)
    case {'CCA','cca'}
        type = "CCA";
        % Get the names of the parameters for this algorithm
        parNames = ["numPC","nArea","nTrial","TrialL"];
        % Get the parameters for this algorithm
        pars = obj.assignEPars(parNames,type);
        try
            % Initialize the data for CCA
            D = cell(obj.nTrial,obj.nArea);
            for aa = 1:obj.nArea
                % Set the area mask to the current area
                obj.aMask = obj.UArea(aa);
                % Get the data for the current area
                D(:,aa) = obj.S;
                % Increment the area counter
            end
            % Set the area mask to all areas
            obj.aMask = obj.UArea(1:end-1);
            % Compute the CCA
            [E,W,CanonCorrelation] = ...
                embedding.CCA(D,pars);
            Winv = cellfun(@pinv,W,'UniformOutput',false);
        catch er
            % If the algorithm fails, set flag to false and rethrow the error
            flag = false;
            rethrow(er);
            return;
        end

    case {'MCCA','mcca'}
        if isscalar(obj)
            [E,W,VarExplained] = findEmbedding(obj,'CCA');
            return;
        else
        type = "MCCA";
        % Get the names of the parameters for this algorithm
        parNames = ["nTrial","TrialL","mcca_k"];
        % Get the parameters for this algorithm
        pars = obj.assignEPars(parNames,type);
        try
            thisNumPc = {obj.NumPC};
            [obj.NumPC] = deal(30);
            % Run MCCA
            [E,W,Winv,Corr]  = embedding.MCCA({obj.E},pars);
            [obj.NumPC] = deal(thisNumPc{:});

            for ss = 1:numel(obj)
                amask = ismember(obj(ss).UArea,obj(ss).aMask_);
                cmask = obj(ss).cMask;
                % Smooth the data using the smoother
                obj(ss).E_(cmask,amask) = E{ss};
                obj(ss).W_(amask) = {W{1} * obj(ss).W_{amask}};
                obj(ss).Winv_(amask) = {obj(ss).Winv_{amask} * Winv{1}};
            end
            return;
        catch er
            flag = false;
            rethrow(er);
            return;
        end
        end
    case {'umap','UMAP'}
        type = "UMAP";
        % UMAP is not yet supported. Print a message and return
        fprintf("%s support is WIP. Stay tuned!%s",type,newline);
        % [E,W,VarExplained] = ...
        %     smoothUMAP(D,pars_);

    case {'t-SNE','tsne','tSNE','t-sne'}
        type = "tSNE";
        % tSNE is not yet supported. Print a message and return
        fprintf("%s support is WIP. Stay tuned!%s",type,newline);
        % [E,W,VarExplained] = ...
        %     smoothTSNE(D,pars_);

    case {'I','identity','noproject','noProject'}
        type = "I";
        % For the identity embedding, just return the original data and
        % matrix
        [E,W,VarExplained] = ...
            deal(obj.S,...
            eye(obj.nUnits),...
            NeuralEmbedding.explainedVar([obj.S{:}], [obj.S{:}]));

    otherwise
        % If the algorithm is not recognized, return NaNs
        [E,W,VarExplained] = deal(nan);
end

obj.currentEmbeddingMethod = type;


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%       Common operations on embedded data                               %
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

if obj.Reproject
    flag = obj.useTMask;
    obj.useTMask = false;
    % Reproject the data using the projection matrix
    E = arrayfun(@(a_idx)embedding.(type).project(obj.S(:,a_idx), W(a_idx)),1:size(obj.S,2),'UniformOutput',false);
    E = cat(2,E{:});
    % Reset the mask to its original value
    obj.useTMask = flag;
end

% standardize data
E_s = E;

% smooth data
amask = ismember(obj.UArea,obj.aMask_);
cmask = obj.cMask;
% Smooth the data using the smoother
obj.E_(cmask,amask) = cellfun(@(x)NeuralEmbedding.smoother(x,...
            obj.postkern,obj.causalSmoothing,obj.useGpu),...
            E_s,'UniformOutput',false);
obj.W_(amask) = W;
obj.Winv_(amask) = Winv;
if exist("VarExplained","var")
    obj.VarExplained_(amask) = VarExplained{:};
end
if exist("CanonCorrelation","var")
    obj.CanonCorrelation_(1:obj.nArea-1) = CanonCorrelation;
end

end

