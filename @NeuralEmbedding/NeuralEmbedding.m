classdef NeuralEmbedding < handle & ...
    matlab.mixin.CustomDisplay
    % NEURALEMBEDDING Store count trials, fitted models, and display state.
    %   Quantitative PCA/FA/GPFA fitting delegates to the embedding package.
    %   Display smoothing and standardization are maintained separately.

    properties(Dependent, SetAccess = private)
        Model cell
        ValidationResults cell
        Results table  % One row per stored record, with its status computed now
        ModelProvenance cell
        ModelAreas string
        RawTime cell
        D   cell  % Spiking original data [nUnits]x[T]
        P   cell  % preprocessed data ready to project
        S   cell  % Smoothed data
        E   cell  % Embedded data
        M   struct

        W   cell  % Projection Matrix
        Winv cell  % inverse projection matrix

        TrialTime   double  % Trial time vector
        TrialL      int64  % Trial length in bins
        UArea
        UConditions  % (String) String array listing all conditions

        Events  struct  % Behavioral events struct array (fields: Ts, name, trial, data)
    end

    properties(Dependent, Access = public)
        tMask  % Time vector mask, ie what time bins to use to embed data
        aMask       string  % Areas selected for computation.
        cMask       string  % Conditions selected for computation.
        Colors  % (double) Matrix containing colors for each condition
        PreKern
        PostKern
        BinWidth

        VarExplained  %(Double) Variance explained by each embedded dimension
        CanonCorr  %(Cell) Canonical correlation (where relevant)
        NumPC

    end

    % Parameters
    properties(Access = public)
        % removeInactiveNeurons
        FRateLim = 0;
        acceptanceRatio = .05;

        % binData
        binwidth = 20;
        useSqrt = true;

        % smoothData
        causalSmoothing = false;
        prekern = 0;

        % zscore
        zscore = false;
        FitOptions struct = struct();

        % Projecting
        useTMask = true;
        postkern = 0;
        Reproject = false
        VarExp = .8;

        % MCCA regularization parameter
        mcca_k = 0.9;

        % General
        useGpu = false
        useParallel = false
        useaMask = true
        usecMask = true

        % Metrics computation
        appendM = false
        baseline_idx = []
        signal_idx = []

        % Metadata
        Meta = struct("AnName", "", "ExpGroup", "");
    end

    properties (GetAccess = public, SetAccess = public)
        MetricResults cell = {}  % Versioned full results; separate from legacy M.
        UnitIds string
        TrialIds string
        GroupIds string
        Animal
        Session

        ProjMatrix  % (Double) Projection Matrix to embedded data

        Area    string  % String array with area classification of each unit/channel
        Conditions string  % String array with area classification of each unit/channel

        nUnits double
        nTrial double
        nArea  double
        nCondition double

        currentEmbeddingMethod string = ""
    end

    properties (Access = private)
        D_ cell  % Raw data
        TrialTime_  % original trial time
        tMask_      cell  % original size mask
        tMaskSub    cell  % stored subsampled mask for speed

        aMask_      string = "AllNeurons"  % stored area mask
        cMask_      string = "AllConditions"  % stored condition mask

        M_ = ...
            struct('type', [], 'date', [], 'condition', ...                      % Metrics struct storing quality matrics.
            [], 'data', [], 'Area', []);
        Events_ = struct('Ts', {}, 'Name', {}, 'Trial', {}, 'Data', {});  % Events struct array (Ts, name, trial, data)
        Models_ cell
        ValidationHistory_ cell = {}
        Records_ cell = {}  % Append-only execution.record structs (NE-SPEC-005, section 4)
        AttachedModelProvenance_ cell = {}
        W_ cell  % projection matrix
        Winv_ cell  % inverse projection matrix
        mu  double = 0  % per unit mean
        ss  double = 1  % per unit variance
        subsampling double = 1  % subsampling, it is updated after binning
        homogeneous logical = false  % flag for trial homogenuity. If all trials all equally long, this is 0

        VarExplained_ double  % cell storing variance explained values
        CanonCorrelation_ cell  % cell storing canonical correlation iof applicable
        numPC double = 3
    end

    % Transient stores
    properties (Access = private)
        P_ cell  % prepro data, ie binned and pruned for inactive neurons
        S_ cell  % Smoothed data
        E_ cell  % Embedded data
    end
    %% Constructor
    methods
        function obj = NeuralEmbedding(D, opts)
        % NEURALEMBEDDING Count trials + explicit reader metadata + fitOptions.
        % Numeric, cell and canonical struct inputs share datareader.read.
        % fitOptions uses embedding.options names and milliseconds. Without
        % a binWidthMs override the input sample width is preserved.
            arguments
                D
                opts.time = []
                opts.unitIds = []
                opts.trialIds = []
                opts.groupIds = []
                opts.fs = []
                opts.area = []
                opts.condition = []
                opts.fitOptions (1, 1) struct = struct()
                opts.animal (1, 1) string = ""
                opts.session (1, 1) string = ""
            end


            fitOptions = opts.fitOptions;
            readerOptions = rmfield(opts, 'fitOptions');
            if isfield(fitOptions, 'unitIds') && ~isempty(fitOptions.unitIds)
                if ~isempty(readerOptions.unitIds)
                    assert(isequal(reshape(string(readerOptions.unitIds), [], 1), reshape(string(fitOptions.unitIds), [], 1)), ...
                        'datareader:Conflict', 'Reader and fitOptions unit IDs disagree.');
                end
                readerOptions.unitIds = fitOptions.unitIds;
            end
            inputData = datareader.read(D, readerOptions);
            D = inputData.counts;
            TrialTime = inputData.time;
            nUnits = inputData.nUnits;
            nTrial = inputData.nTrials;
            Condition = inputData.condition;
            Area = inputData.area;
            Dishomogeneous = ~inputData.homogeneous;
            obj.UnitIds = inputData.unitIds;
            obj.TrialIds = inputData.trialIds;
            obj.GroupIds = inputData.groupIds;
            obj.Meta.ReaderProvenance = inputData.provenance;
            obj.Models_ = cell(1, 1+numel(unique(Area)));
            % Store the raw data
            obj.D_ = D(:);

            obj.homogeneous = ~Dishomogeneous;
            % Store the number of areas
            obj.nArea = numel(unique(Area));
            obj.nCondition = numel(unique(Condition));
            % Pre-allocate the embedded data
            obj.E_ = cell(nTrial, 1 + obj.nArea);
            obj.W_ = cell(1, 1 + obj.nArea);
            obj.Winv_ = cell(1, 1 + obj.nArea);

            % Store the original trial time
            obj.TrialTime_ = TrialTime(:);
            % Store the number of units and trials
            obj.nUnits = nUnits;
            obj.nTrial = nTrial;
            % Store the condition labels
            obj.Conditions = Condition(:);
            % Store the area labels
            obj.Area = Area(:);

            % Store the original time mask
            obj.tMask = cellfun(@(t) true(length(t), 1), obj.TrialTime_, ...
                'UniformOutput', false);
            obj.Animal = inputData.animal;
            obj.Session = inputData.session;


            if ~isfield(fitOptions, 'binWidthMs')
                fitOptions.binWidthMs = inputData.sampleWidthMs;
            end
            p = embedding.options(fitOptions);
            ratio = p.binWidthMs/inputData.sampleWidthMs;
            assert(ratio >= 1-1e-8 && abs(ratio-round(ratio)) < 1e-8, 'embedding:BinWidth', ...
                'binWidthMs must be an integer multiple of the input sample width.');
            obj.binwidth = round(ratio);
            obj.numPC = p.dimension;
            obj.useSqrt = strcmp(p.transform, 'sqrt');
            obj.zscore = p.standardize;
            obj.prekern = p.smoothWidthMs/inputData.sampleWidthMs;
            obj.FRateLim = p.minRateHz;
            obj.acceptanceRatio = p.minActiveTrialFraction;
            obj.FitOptions = rmfield(p, {'dimension', 'binWidthMs', 'transform', 'standardize', ...
                'smoothWidthMs', 'minRateHz', 'minActiveTrialFraction', 'unitIds'});

            performPrePro(obj);
        end

        function performPrePro(obj)
        % PERFORMPREPRO Clear fitted caches and rebuild binned counts and display data.
        %   Raw trials remain in D_. Complete bins are stored in P_; display
        %   smoothing is stored in S_. All-trial display moments are stored in
        %   mu and ss and applied by get.S when zscore is enabled.
        %
        %   Unit filtering and quantitative preprocessing are learned separately
        %   by embedding.fit from its training observations.

            obj.invalidateDerivedState("", "preprocessing changed");
            obj.Models_ = cell(1, 1+obj.nArea);
            obj.AttachedModelProvenance_ = cell(1, 1+obj.nArea);
            obj.E_ = cell(obj.nTrial, 1+obj.nArea);
            obj.W_ = cell(1, 1+obj.nArea);
            obj.Winv_ = cell(1, 1+obj.nArea);
            obj.VarExplained_ = [];
            obj.subsampling = 1;
            obj.tMask = obj.tMask_;

            obj.removeInactiveNeurons();

            obj.binData();

            obj.smoothData();

            obj.zscoreData();
        end
        function addEvents(obj, evts)
        % ADDEVENTS Add behavioral events to the NeuralEmbedding object.
        %   ADDEVENTS(OBJ, EVTS) adds events stored in the struct array EVTS to
        %   the object. EVTS must be a struct array with the following fields:
        %     Ts    - (double) timestamp relative to trial start (0 = trial alignment)
        %     Name  - (string or char) event name/label
        %     Trial - (double) trial index (1-based)
        %     Data  - (optional) any additional data (reserved for future use)
        %
        %   To convert events with absolute timestamps to the required relative
        %   format, use the static utility:
        %     evts = NeuralEmbedding.absoluteToRelativeEvents(evts, ...
        %         'trialStartReference', trialStartTimes)
        %
        %   See also NeuralEmbedding.absoluteToRelativeEvents
            arguments
                obj  NeuralEmbedding
                evts struct
            end

            evts = evts(:);  % normalise to column vector

            ff = fieldnames(evts);
            requiredFields = {'Ts', 'Name', 'Trial'};
            if ~all(ismember(requiredFields, ff))
                error('NeuralEmbedding:addEvents:invalidFields', ...
                    ['Event structure must contain the fields: ' ...
                    strjoin(requiredFields, ', ') '.']);
            end

            % Add optional data field if absent
            if ~ismember('Data', ff)
                [evts.Data] = deal([]);
            end

            % remove extra fields
            ffToRemove = setdiff(ff, fieldnames(obj.Events_));
            evts = rmfield(evts, ffToRemove);

            % Event Trial is the original 1-based object trial index. Do
            % not compress sparse event-bearing trials to consecutive IDs:
            % that would misplace event markers after condition selection.
            assert(all(arrayfun(@(e)isnumeric(e.Trial) && isscalar(e.Trial) && ...
                isfinite(e.Trial) && e.Trial >= 1 && e.Trial <= obj.nTrial && ...
                e.Trial == round(e.Trial), evts)), ...
                'NeuralEmbedding:addEvents:invalidTrial', ...
                'Each event Trial must be an integer in [1, %d].', obj.nTrial);
            obj.Events_ = [obj.Events_; evts(:)];

        end
    end

    %% Dependent methods
    methods
        % Returns raw sparse data
        function value = get.D(obj)
            value = obj.D_;
        end
        function value = get.RawTime(obj)
            value = obj.TrialTime_;
        end
        function value = get.ValidationResults(obj)
        % Historical CV records, including records invalidated by preprocessing.
            value = obj.ValidationHistory_;
        end
        function value = get.Results(obj)
        % Results  Table of stored records: id, kind, area, method, dimension,
        %   origin, createdUTC, parents and status (computed on read).
            [list, status] = obj.records();
            n = numel(list);
            [id, kind, area, method, origin, created] = deal(strings(n, 1));
            dimension = nan(n, 1);
            parents = cell(n, 1);
            for k = 1:n
                r = list{k};
                [id(k), kind(k), area(k), origin(k), created(k)] = deal(r.id, r.kind, r.area, r.origin, r.createdUTC);
                parents{k} = r.parents;
                if isfield(r.options, 'method')
                    method(k) = string(r.options.method);
                end
                if isfield(r.options, 'dimension') && isscalar(r.options.dimension)
                    dimension(k) = r.options.dimension;
                end
            end
            value = table(id, kind, area, method, dimension, origin, created, parents, status, ...
                'VariableNames', {'id', 'kind', 'area', 'method', 'dimension', 'origin', ...
                'createdUTC', 'parents', 'status'});
        end
        function value = get.ModelAreas(obj)
        % Area labels in the same order as Model and ModelProvenance.
            value = obj.UArea(ismember(obj.UArea, obj.aMask_));
        end
        function value = get.ModelProvenance(obj)
        % Provenance for the selected area's frozen descriptive fit.
            value = obj.AttachedModelProvenance_(ismember(obj.UArea, obj.aMask_));
        end
        function value = get.Model(obj)
        % Return fitted model records for the selected areas.

            value = obj.Models_(ismember(obj.UArea, obj.aMask_));
        end

        function value = get.P(obj)
        % Unsmoothed raw binned counts; fit performs training-only transforms.
            amask = obj.aMask;
            cmask = obj.cMask;
            masks = obj.tMask(cmask);
            value = cell(sum(cmask), size(amask, 2));
            for j = 1:size(amask, 2)
                value(:, j) = cellfun(@(x, t)x(amask(:, j), t), obj.P_(cmask), masks, 'UniformOutput', false);
            end
        end

        function value = get.S(obj)
        % Return selected display data with optional all-trial standardization.
        %   These values are not converted to spikes/s by this getter.

            amask = obj.aMask;
            cmask = obj.cMask;

            value = cell(sum(any(cmask, 2)), size(amask, 2));
            for amIdx = 1:size(amask, 2)
                if obj.zscore
                    value(:, amIdx) = cellfun(@(x, tmask)(x(amask(:, amIdx), tmask)...
                        - obj.mu(amask(:, amIdx)))...
                        ./obj.ss(amask(:, amIdx)), ...
                        obj.S_(cmask), obj.tMask(cmask), ...
                        'UniformOutput', false);
                else
                    value(:, amIdx) = cellfun(@(x, tmask)x(amask(:, amIdx), tmask), ...
                        obj.S_(cmask), obj.tMask(cmask), ...
                        'UniformOutput', false);
                end
            end
        end

        % Returns embedded data
        function value = get.E(obj)
            value = obj.E_(obj.cMask, ismember(obj.UArea, obj.aMask_));
            for j = 1:numel(value)
                if isempty(value{j})
                    continue;
                end
                assert(size(value{j}, 1) >= obj.numPC, 'embedding:Rank', 'Refit for the requested dimension.');
                value{j} = value{j}(1:obj.numPC, :);
            end
        end

        function value = get.W(obj)
            amask = ismember(obj.UArea, obj.aMask_);
            value = obj.W_(amask);
            value = cellfun(@(w)w(1:obj.numPC, :), value, ...
                'UniformOutput', false, 'ErrorHandler', @(S, n)errorFunc(S, obj.numPC));
            function e = errorFunc(S, varargin)
                e = zeros(varargin{1}, 0);
            end
        end
        function value = get.Winv(obj)
            amask = ismember(obj.UArea, obj.aMask_);
            if isempty(obj.Winv_{amask})
                obj.Winv_{amask} = pinv(obj.W_{amask});
            end
            value = obj.Winv_(amask);
            value = cellfun(@(w)w(:, 1:obj.numPC), value, ...
                'UniformOutput', false, 'ErrorHandler', @(S, n)errorFunc(S, obj.numPC));
            function e = errorFunc(S, varargin)
                e = zeros(0, varargin{1});
            end
        end

        function value = get.M(obj)
            this = obj.M_;
            if all(arrayfun(@(t)all(structfun(@isempty, t)), this))
                this = this([]);
            end

            [this.animal] = deal(obj.Animal);
            [this.session] = deal(obj.Session);
            args = {};
            if isscalar(this)
                args = [args, {"AsArray", true}];
            end
            value = struct2table(this, args{:});
        end
        % Returns unique experimental conditions.
        function value = get.UConditions(obj)
            value = [string(unique(obj.Conditions(:))); "AllConditions"];
        end

        function value = get.UArea(obj)
        % Return recorded area labels plus the AllNeurons selection.
            value = [string(unique(obj.Area(not(ismissing(obj.Area))))); "AllNeurons"];
        end

        % Returns the events struct array.
        function value = get.Events(obj)
            value = obj.Events_;
        end
        % Returns updated TrialTime wrt subsampling and tMask.
        function value = get.TrialTime(obj)
            source = obj.TrialTime_(obj.cMask);
            masks = obj.tMask(obj.cMask);
            if obj.Reproject
                masks = cellfun(@(m)true(size(m)), masks, 'UniformOutput', false);
            end
            value = cell(size(source));
            for j = 1:numel(source)
                t = source{j};
                nb = floor(numel(t)/obj.subsampling);
                centres = mean(reshape(t(1:nb*obj.subsampling), obj.subsampling, nb), 1);
                value{j} = centres(masks{j});
            end
        end
        function value = get.TrialL(obj)
            value = cellfun(@numel, obj.TrialTime, 'UniformOutput', false);
        end
        function value = get.tMask(obj)
            if obj.useTMask
                value = obj.tMaskSub;
            else
                value = cellfun(@(m)true(size(m)), obj.tMaskSub, 'UniformOutput', false);
            end
        end
        function set.tMask(obj, val)
            if islogical(val)
                val = {val};
            end
            if iscell(val) && numel(val) == 1 && obj.homogeneous
                val = repmat(val, obj.nTrial, 1);
            end
            assert(iscell(val) && numel(val) == obj.nTrial, 'embedding:TimeMask', ...
                'One logical mask per trial required.');
            val = val(:);
            assert(all(cellfun(@(m, t)islogical(m) && numel(m) == numel(t), val, obj.TrialTime_)), ...
                'embedding:TimeMask', 'Masks must match raw trial lengths.');
            if ~isempty(obj.tMask_) && ~isequal(obj.tMask_, ...
                    cellfun(@(m)m(:), val, 'UniformOutput', false))
                obj.invalidateDerivedState("", "time selection changed");
                obj.Models_ = cell(1, 1+obj.nArea);
                obj.AttachedModelProvenance_ = cell(1, 1+obj.nArea);
                obj.E_ = cell(obj.nTrial, 1+obj.nArea);
                obj.W_ = cell(1, 1+obj.nArea);
                obj.Winv_ = cell(1, 1+obj.nArea);
            end
            obj.tMask_ = cellfun(@(m)m(:), val, 'UniformOutput', false);
            obj.tMaskSub = cell(size(val));
            for j = 1:numel(val)
                nb = floor(numel(val{j})/obj.subsampling);
                obj.tMaskSub{j} = all(reshape(val{j}(1:nb*obj.subsampling), obj.subsampling, nb), 1);
            end
        end

        % Returns up to date aMask .
        %
        %   val = obj.get.aMask() returns the area mask.
        %
        %   The area mask is a logical array that marks the neurons that
        %   satisfy the area mask. If the area mask is not specified, all
        %   neurons are marked as true.
        function value = get.aMask(obj)
            if obj.useaMask
                % Get the area mask as a string
                str = obj.aMask_;
                % Check if the area mask string matches one of the areas
                % provided during initialization
                value = obj.Area == str';
                % If the area mask is "AllNeurons", mark all neurons as true
                if any(strcmp(str, "AllNeurons"))
                    value(:, strcmp(str, "AllNeurons")) = true;
                end
            else
                % If the area mask is not specified, mark all neurons as true
                str = "AllNeurons";
                value = true(obj.nUnits, 1);
            end
            if obj.calledByBase
                fprintf(1, 'aMask (i.e. area mask) set to %s.\n', str);
            end
        end
        % Sets the area mask to the value specified by the input string.
        %
        %   The input string should match one of the areas provided during
        %   initialization. If the input string is empty, or matches "none" or
        %   "all", all neurons are marked as true.
        function set.aMask(obj, val)

            if isstring(val)
                uAIdx = ismember(obj.UArea(1:end-1), val);
                obj.aMask_ = obj.UArea(uAIdx);

                if any(val == "" | strcmpi(val, "none") | strcmpi(val, "all") | strcmpi(val, "AllNeurons"))
                    obj.aMask_ = [ obj.aMask_;"AllNeurons"];
                end
            else
                error('Input must be string')
            end
        end

        % Returns up to date cMask .
        function value = get.cMask(obj)
        % GET.CMASK get condition mask
        %
        %   val = get.cMask() returns the condition mask.
        %
        %   The condition mask is a logical array that marks the trials that
        %   satisfy the condition mask. If the condition mask is not specified,
        %   all trials are marked as true.
            if obj.usecMask
                str = obj.cMask_;
                value = ismember(obj.Conditions, str);
                if any(strcmp(str, "AllConditions"))
                    value = value | 1;
                end
            else
                str = "AllConditions";
                value = true(1, obj.nTrial);
            end
            if obj.calledByBase
                fprintf(1, 'cMask (i.e. condition mask) set to %s.\n', str);
            end;
        end
        function set.cMask(obj, val)
        % SET.CMASK set condition mask
        %
        %   set.cMask(val) sets the condition mask to the string
        %   val. If the condition mask is not specified, all trials
        %   are marked as true.
        %
        %   val can be
        %
        %   - a string matching one of the conditions in
        %     obj.UConditions
        %   - "" or "none" to set condition mask to all conditions
        %   - "all" to set condition mask to all conditions
            if isstring(val) && ...
                any(ismember(obj.UConditions, val))
                obj.cMask_ = val;
            elseif isstring(val) && ...
                val == "" || strcmpi(val, "none") || strcmpi(val, "all")
                obj.cMask_ = "AllConditions";
            else
                error('Input is either not string or does not match conditions provided during initialization.')
            end
        end
        function value = get.PreKern(obj)
            value = obj.prekern*diff(obj.TrialTime_{1}(1:2))*1000;
        end
        function set.PreKern(obj, val)
            validateattributes(val, {'numeric'}, {'scalar', 'finite', 'nonnegative'});
            obj.prekern = val/1000/diff(obj.TrialTime_{1}(1:2));
            obj.performPrePro();
        end
        function value = get.PostKern(obj)
            value = obj.postkern;
        end
        function set.PostKern(obj, val)
            assert(val == 0, 'embedding:PostSmoothing', 'Post-smoothing is disabled for quantitative embeddings.');
            obj.postkern = 0;
        end
        function set.BinWidth(obj, val)
            step = diff(obj.TrialTime_{1}(1:2))*1000;
            validateattributes(val, {'numeric'}, {'scalar', 'positive', 'finite'});
            assert(abs(val/step-round(val/step)) < 1e-8, 'embedding:BinWidth', ...
                'Bin width must be an integer number of samples.');
            obj.binwidth = round(val/step);
            obj.performPrePro();
        end
        function value = get.BinWidth(obj)
            value = obj.binwidth*diff(obj.TrialTime_{1}(1:2))*1000;
        end
        function value = get.VarExplained(obj)
            models = obj.Model;
            value = cell(size(models));
            for j = 1:numel(models)
                if ~isempty(models{j})
                    value{j} = models{j}.cumulativeVariance;
                end
            end
        end
        function value = get.CanonCorr(obj)
            amask = ismember(obj.UArea, obj.aMask_);
            if isempty(obj.CanonCorrelation_) || ...
                length(obj.CanonCorrelation_) < find(amask, 1, 'last')
                % TODO, not sure if makes sense
            end
            nMask = numel(obj.aMask_);
            value_tmp = cell(1, (nMask-1)*(nMask-2)/2);
            str = repmat("", (nMask-1)*(nMask-2)/2);
            idx = 1;
            for ii = 1:nMask-1
                for jj = ii+1:nMask
                    str(idx) = obj.aMask_(ii)+"_"+obj.aMask_(jj);
                    value_tmp{idx} = obj.CanonCorrelation_(ii);
                    idx = idx + 1;
                end
            end
            value = cell2struct(value_tmp, str);
        end

        function value = get.NumPC(obj)
            value = obj.numPC;
        end
        function set.NumPC(obj, value)
            validateattributes(value, {'numeric'}, {'scalar', 'integer', 'positive'});
            obj.numPC = value;
            obj.VarExplained_ = repmat([], 1, obj.nArea);
        end
    end
    %% Preprocessing methods
    methods (Access = private)
        function invalidateDerivedState(obj, area, reason)
        % Mark previous measurements and CV history as stale when their
        % input population or fitted representation has been replaced.
            for kk = 1:numel(obj.MetricResults)
                r = obj.MetricResults{kk};
                if ~isstruct(r)
                    continue;
                end
                if strlength(area) > 0 && isfield(r, 'metadata') && ...
                        isfield(r.metadata, 'Area') && ...
                        ~any(string(r.metadata.Area) == area)
                    continue;
                end
                r.status = "stale";
                r.valid = false;
                r.staleReason = string(reason);
                obj.MetricResults{kk} = r;
            end
            if strlength(area) == 0
                for kk = 1:numel(obj.ValidationHistory_)
                    entry = obj.ValidationHistory_{kk};
                    entry.status = "stale";
                    entry.staleReason = string(reason);
                    obj.ValidationHistory_{kk} = entry;
                end
            end
        end
        function removeInactiveNeurons(obj)
        % Never replace observations. Fit applies a recorded training-only mask.
            obj.P_ = obj.D_;
        end
        function binData(obj)
        % Sum consecutive raw bins separately within each trial.
        %   binwidth is a sample count; trailing incomplete bins are discarded.

            validateattributes(obj.binwidth, {'numeric'}, {'scalar', 'positive', 'integer'});
            for j = 1:obj.nTrial
                raw = full(obj.D_{j});
                nb = floor(size(raw, 2)/obj.binwidth);
                assert(nb >= 2, 'embedding:Bins', 'Each trial needs at least two full bins.');
                obj.P_{j} = reshape(sum(reshape(raw(:, 1:nb*obj.binwidth), obj.nUnits, obj.binwidth, nb), ...
                    2), obj.nUnits, nb);
            end
            obj.subsampling = obj.binwidth;
            obj.tMask = obj.tMask_;
        end

        function smoothData(obj)
        %% SMOOTHDATA Rebuild the smoothed display counts in S_.
        %   Convert the Gaussian width from raw samples to current bins.
        %   causalSmoothing and useGpu select the existing smoothing options.

            obj.S_ = cellfun(@(x)NeuralEmbedding.smoother(x, ...
                obj.prekern/obj.binwidth, obj.causalSmoothing, obj.useGpu), ...
                obj.P_, 'UniformOutput', false);

        end

        function zscoreData(obj)
        %% ZSCOREDATA Cache all-trial moments for optional display standardization.
        %   This method updates mu and ss. The get.S accessor applies them;
        %   S_ itself is not standardized here. Zero standard deviations become one.

            obj.mu = mean([obj.S_{:}], 2);
            obj.ss = std([obj.S_{:}], [], 2);
            obj.ss(obj.ss == 0) = 1;

        end
    end

    %% Compute embeddings
    methods (Access = public)
        [E, W, VarExplained] = findEmbedding(obj, type, projectOnly)

        function [f, xi, evtLbl] = computeEventDensity(obj, eventToPlot, nbins, npoints)
        % COMPUTEEVENTDENSITY Compute event-density estimates along normalized trial arclength.
        %
        %   [F, XI, EVTLBL] = COMPUTEEVENTDENSITY(OBJ)
        %   computes kernel density estimates for all event labels in OBJ.Events,
        %   using a normalized arclength representation of each trial.
        %
        %   [F, XI, EVTLBL] = COMPUTEEVENTDENSITY(OBJ, EVENTTOPLOT)
        %   restricts the computation to the requested event label(s). EVENTTOPLOT
        %   can be:
        %       - "all"              : use all unique event names in OBJ.Events
        %       - string scalar      : use one event label
        %       - string array/cell  : use multiple event labels
        %
        %   [F, XI, EVTLBL] = COMPUTEEVENTDENSITY(OBJ, EVENTTOPLOT, NBINS)
        %   uses NBINS bins to discretize the normalized arclength within each
        %   trial before assigning event locations and occupancy weights.
        %
        %   [F, XI, EVTLBL] = COMPUTEEVENTDENSITY(OBJ, EVENTTOPLOT, NBINS, NPOINTS)
        %   evaluates the kernel density estimate at NPOINTS positions.
        %
        %   Inputs
        %   OBJ : scalar object or object array
        %       Object containing at least the following fields/properties:
        %           - Events      : struct array with fields Name, Trial, Ts
        %           - E           : per-trial trajectory data
        %           - TrialTime   : per-trial timestamps
        %           - nTrial      : number of trials
        %           - Animal      : used for warnings/titles only
        %           - Session     : used for warnings/titles only
        %
        %   EVENTTOPLOT : string, string array, cellstr, or "all"
        %       Event label(s) to include in the density estimate.
        %
        %   NBINS : positive integer, default = 50
        %       Number of normalized arclength bins used to estimate occupancy.
        %
        %   NPOINTS : positive integer, default = 50
        %       Number of evaluation points used by KSDENSITY.
        %
        %   Outputs
        %   F : numeric array
        %       Density values returned by KSDENSITY. Size is
        %       [numel(EVTLBL) x NPOINTS] for scalar OBJ.
        %       If OBJ is an array, F is a cell array with one entry per object.
        %
        %   XI : numeric array
        %       Evaluation points associated with F. Same size/layout as F.
        %
        %   EVTLBL : string array
        %       Event labels corresponding to the rows of F and XI.
        %       If OBJ is an array, EVTLBL is a cell array with one entry per object.
        %
        %   Description
        %   For each trial, the trajectory is converted to cumulative arclength and
        %   normalized to the interval [0, 1]. Event timestamps are matched to the
        %   nearest sample in TrialTime, then assigned to the corresponding
        %   normalized arclength bin. A weighted kernel density estimate is computed
        %   for each event label, where weights are inversely proportional to the
        %   occupancy of the arclength bin in that trial.
        %
        %   Notes
        %   - Trials are processed once and reused across event groups for speed.
        %   - Events outside the TrialTime interval are ignored.
        %   - Labels with too few valid samples return NaN rows in F and XI.
        %   - This function computes data only and does not create a figure.
        %
        %   Example
        %   [f, xi, evtLbl] = obj.computeEventDensity("reward", 50, 100);
        %
        %   See also KSDENSITY, HISTCOUNTS, INTERP1
            if nargin < 2 || isempty(eventToPlot)
                eventToPlot = "all";
            end
            if nargin < 3 || isempty(nbins)
                nbins = 50;
            end
            if nargin < 4 || isempty(npoints)
                npoints = 50;
            end

            eventToPlot = string(eventToPlot);
            f = [];
            xi = [];
            evtLbl = strings(1, 0);

            if ~isscalar(obj)
                nObj = numel(obj);
                [f, xi, evtLbl] = deal(cell(1, nObj));
                for oo = 1:nObj
                    [f{oo}, xi{oo}, evtLbl{oo}] = obj(oo).computeEventDensity( ...
                        eventToPlot, nbins, npoints);
                end
                return
            end

            if isempty(obj.Events)
                warning("%s %s has no events, skipping!", obj.Animal, obj.Session);
                return
            end

            % Pull event fields once
            eventNames = string({obj.Events.Name});
            eventTrials = [obj.Events.Trial];
            eventTs = [obj.Events.Ts];

            if isscalar(eventToPlot) && eventToPlot == "all"
                evtLbl = unique(eventNames);
            else
                evtLbl = eventToPlot(:).';
            end

            [isSelectedEvent, evtGroup] = ismember(eventNames, evtLbl);

            if ~any(isSelectedEvent)
                warning("No matching events found for requested label(s).");
                f = nan(numel(evtLbl), npoints);
                xi = nan(numel(evtLbl), npoints);
                return
            end

            % Preallocate output containers by label
            countsPerGroup = accumarray(evtGroup(isSelectedEvent).', 1, ...
                [numel(evtLbl), 1], @sum, 0);

            eventData = arrayfun(@(n) nan(1, n), countsPerGroup, ...
                'UniformOutput', false);
            weights = arrayfun(@(n) nan(1, n), countsPerGroup, ...
                'UniformOutput', false);
            writePos = ones(numel(evtLbl), 1);

            % Global bin geometry
            edges = linspace(0, 1, nbins + 1);
            midPoints = edges(1:end-1) + diff(edges) ./ 2;
            midPoints = [midPoints nan];

            % Process each trial once
            for tt = 1:obj.nTrial

                evtMask = isSelectedEvent & (eventTrials == tt);
                if ~any(evtMask)
                    continue
                end

                cumarc = cumulativeArclength(obj.E{tt});

                maxArc = max(cumarc);
                if isempty(maxArc) || ~isfinite(maxArc) || maxArc <= 0
                    continue
                end

                cumarc = cumarc ./ maxArc;

                [arcDensity, ~, binArcIdx] = histcounts([0; cumarc], edges);
                arcDensity = [arcDensity nan];

                trialTime = obj.TrialTime{tt}(:);

                thisTs = eventTs(evtMask);
                thisGroup = evtGroup(evtMask);

                thisEventData = nan(1, numel(thisTs));
                thisWeights = nan(1, numel(thisTs));

                valid = thisTs > trialTime(1) & thisTs < trialTime(end);

                if any(valid)
                    nearestIdx = interp1(trialTime, 1:numel(trialTime), ...
                        thisTs(valid), "nearest");

                    nearestIdx = round(nearestIdx);
                    nearestIdx = max(1, min(numel(binArcIdx), nearestIdx));

                    thisBins = binArcIdx(nearestIdx);
                    thisBins(thisBins == 0) = nbins + 1;

                    thisEventData(valid) = midPoints(thisBins);
                    thisWeights(valid) = arcDensity(thisBins);
                end

                presentGroups = unique(thisGroup);
                for kk = 1:numel(presentGroups)
                    gidx = presentGroups(kk);
                    m = (thisGroup == gidx);
                    n = nnz(m);

                    idx = writePos(gidx):(writePos(gidx) + n - 1);
                    eventData{gidx}(idx) = thisEventData(m);
                    weights{gidx}(idx) = thisWeights(m);

                    writePos(gidx) = writePos(gidx) + n;
                end
            end

            % KDE
            f = nan(numel(evtLbl), npoints);
            xi = nan(numel(evtLbl), npoints);

            for ee = 1:numel(evtLbl)
                valid = ~isnan(eventData{ee}) & ~isnan(weights{ee}) & (weights{ee} > 0);

                if nnz(valid) < 2
                    continue
                end

                [f(ee, :), xi(ee, :)] = ksdensity(eventData{ee}(valid), ...
                    Weights = 1 ./ weights{ee}(valid), ...
                    NumPoints = npoints, ...
                    Bandwidth = "normal-approx", ...
                    Support = [0-eps 1+eps], ...
                    BoundaryCorrection = "reflection");
            end
        end
    end

    %% Result records (NE-SPEC-005, sections 2-4)
    methods (Access = public)
        [list, status] = records(obj, varargin)
        function added = addRecords(obj, list)
        % ADDRECORDS Append records; a record whose id is already stored is skipped.
        %   ADDED = ne.addRecords(LIST) takes one execution.record struct or a
        %   cell array of them and returns the ids actually appended.
            if isstruct(list)
                list = {list};
            end
            stored = string(cellfun(@(r)r.id, obj.Records_, 'UniformOutput', false));
            added = strings(1, 0);
            for k = 1:numel(list)
                r = list{k};
                assert(isstruct(r) && isscalar(r) && all(isfield(r, {'schemaVersion', 'id', 'kind', ...
                    'inputs', 'parents', 'environment', 'payload'})), ...
                    'NeuralEmbedding:Record', 'Supply records built by execution.record.');
                if ~ismember(r.id, [stored, added])
                    obj.Records_{end+1, 1} = r;
                    added(end+1) = r.id; %#ok<AGROW>
                end
            end
        end
        function r = record(obj, id)
        % RECORD The stored record with this id.
            ids = string(cellfun(@(x)x.id, obj.Records_, 'UniformOutput', false));
            k = find(ids == string(id));
            assert(isscalar(k), 'NeuralEmbedding:RecordNotFound', 'No stored record %s.', id);
            r = obj.Records_{k};
        end
        function removeRecords(obj, ids)
        % REMOVERECORDS Drop stored records by id; the only way a record leaves the store.
            stored = string(cellfun(@(x)x.id, obj.Records_, 'UniformOutput', false));
            obj.Records_(ismember(stored, string(ids))) = [];
        end
    end

    %% Frozen-model and validation workflow
    methods (Access = public)
        provenance = attachModel(obj, area, model, varargin)
        entry = attachValidation(obj, cv, area, varargin)
        cv = validateEmbedding(obj, methodNames, dimensions, varargin)
        entries = validationFor(obj, area, varargin)
        figures = plotValidation(obj, varargin)
        result = fitQuality(obj, varargin)
        figures = plotDims(obj, varargin)
    end

    %% Compute manifold metrics
    methods (Access = public)
        [result, valid] = computeMetrics(obj, type, varargin)
        in = metricInput(obj, metadata)
    end

    %% Plot data
    methods
        function plot3(obj, maxT, eventToPlot)
        % PLOT3  Plot embedded neural trajectories in the first three dimensions.
        %   PLOT3(OBJ) plots up to 40 trials (default). Trials are coloured by
        %   time and selected as the closest to the median trajectory.
        %   If events have been added via addEvents, they are overlaid as
        %   markers on the trajectories and a legend is shown.
        %
        %   PLOT3(OBJ, MAXT) uses at most MAXT trajectories.
        %
        %   See also NeuralEmbedding.addEvents
            if nargin < 2
                maxT = 40;
                eventToPlot = "";
            end
            if nargin < 3
                eventToPlot = "";
            end

            if not(isscalar(obj))
                arrayfun(@(o)o.plot3(maxT, eventToPlot), obj);
                return;
            end

            % Cache selected trajectories. The interactive display requires
            % three fitted dimensions, without changing the fitted rank.
            E_ = obj.E;
            assert(~isempty(E_) && all(cellfun(@(x)~isempty(x) && size(x, 1) >= 3, E_(:))), ...
                'NeuralEmbedding:PlotRank', 'plot3 requires three fitted and displayed dimensions.');

            reducedE_ = cellfun(@(x)[x(1:3, :) nan(3, 1)], ...
                E_, ...
                'UniformOutput', false);
            t = cellfun(@(t)[t(:)' nan], ...
                obj.TrialTime, ...
                'UniformOutput', false);
            nT = sum(obj.cMask);
            MaxLines = min(nT, maxT);
            % idx = randperm(nT,MaxLines);
            trialTime = obj.TrialTime;
            assert(all(cellfun(@(x,t)size(x, 2) == numel(t), E_(:, 1), trialTime)), ...
                'NeuralEmbedding:TrialGrid', 'Latent trajectories and selected time grids disagree.');
            closestIdx = findClosestN(E_(:, 1), MaxLines, trialTime);
            selectedTrialIdx = find(obj.cMask);
            selectedTrialIdx = selectedTrialIdx(closestIdx);

            t = [t{closestIdx}];

            % Prepare event-overlay data (unique names, colours, markers)
            if not(isempty(obj.Events_))
                evts = obj.Events_(ismember([obj.Events_.Name], string(eventToPlot)));
            else
                evts = obj.Events_;
            end
            hasEvents = ~isempty(evts);
            if hasEvents
                evtNames = string({evts.Name});
                uEvtNames = unique(evtNames, 'stable');
                nEvtTypes = numel(uEvtNames);
                evtMarkers = {'o', 's', '^', 'v', 'd', 'p', 'h', '*', '+', 'x'};
                evtColors = lines(nEvtTypes);
            end

            for aa = 1:size(reducedE_, 2)
                reducedE = [reducedE_{closestIdx, aa}];
                fig = figure;
                ax = axes(fig);
                surface(ax, [reducedE(1, :);reducedE(1, :)], ...
                    [reducedE(2, :);reducedE(2, :)], ...
                    [reducedE(3, :);reducedE(3, :)], ...
                    [t;t], ...
                    'facecol', 'no', ...
                    'edgecol', 'interp', ...
                    'linew', 1)

                % Overlay events as 3-D markers
                if hasEvents
                    hold(ax, 'on');
                    legendHandles = gobjects(1, nEvtTypes);
                    nValid = 0;
                    for en = 1:nEvtTypes
                        thisName = uEvtNames(en);
                        nameIdx = evtNames == thisName;
                        thisEvts = evts(nameIdx);
                        thisTrIdx = [thisEvts.Trial];

                        xPts = zeros(1, 0);
                        yPts = zeros(1, 0);
                        zPts = zeros(1, 0);
                        for tr_i = 1:numel(closestIdx)
                            trAbsIdx = selectedTrialIdx(tr_i);
                            trEvtMask = thisTrIdx == trAbsIdx;
                            if ~any(trEvtMask)
                                continue;
                            end

                            trialT = obj.TrialTime{closestIdx(tr_i)};
                            trialE = E_{closestIdx(tr_i), aa};
                            if isempty(trialE) || size(trialE, 1) < 3
                                continue;
                            end
                            trialE3 = trialE(1:3, :);

                            for ev = reshape(find(trEvtMask), 1, [])
                                [~, tIdx] = min(abs(trialT - thisEvts(ev).Ts));
                                xPts(end+1) = trialE3(1, tIdx);  %#ok<AGROW>
                                yPts(end+1) = trialE3(2, tIdx);  %#ok<AGROW>
                                zPts(end+1) = trialE3(3, tIdx);  %#ok<AGROW>
                            end
                        end

                        if ~isempty(xPts)
                            mk = evtMarkers{mod(en-1, numel(evtMarkers)) + 1};
                            nValid = nValid + 1;
                            legendHandles(nValid) = scatter3(ax, xPts, yPts, zPts, ...
                                50, evtColors(en, :), mk, 'filled', ...
                                'DisplayName', thisName, ...
                                'LineWidth', 1.5, 'MarkerFaceAlpha', .6);
                        end
                    end

                    if nValid > 0
                        legend(ax, legendHandles(1:nValid));
                    end
                end

                title(ax, obj.Animal + " " + obj.Session + " " + obj.aMask_(aa))
                xlabel(ax, 'Dimension 1');
                ylabel(ax, 'Dimension 2');
                zlabel(ax, 'Dimension 3');
                colorbar(ax)
            end

            function idx = findClosestN(traj, N, times)
                % Rank only when physical time grids agree. For unequal
                % grids, use original selected-trial order without warping.
                compatible = all(cellfun(@(x,t)size(x, 2) == numel(t), traj, times));
                sameGrid = compatible && all(cellfun(@(t) ...
                    isequal(t(:), times{1}(:)), times));
                if ~sameGrid
                    idx = 1:N;
                    return;
                end
                m = median(cat(3, traj{:}), 3);
                distance = cellfun(@(x)sum((x(1:3, :) - m(1:3, :)).^2, 'all'), traj);
                [~, idx] = sort(distance);
                idx = idx(1:N);
            end

        end


        function peth(obj)
            if not(isscalar(obj))
                arrayfun(@(o)o.peth, obj);
                return;
            end

            if not(obj.homogeneous)
                error('NeuralEmbedding:TrialGrid', ...
                    'peth requires equal-length trial windows; no interpolation is applied.');
            end
            f = figure('Units', 'pixels', 'Position', [4 42 1100 940], 'Color', [1 1 1]);
            BakCond = obj.cMask_;
            BakArea = obj.aMask_;
            ii = 1;
            for aa = 1:numel(obj.UArea)
                thisArea = obj.UArea(aa);
                obj.aMask = thisArea;
                for uu = 1:numel(obj.UConditions)
                    thisCond = obj.UConditions(uu);
                    obj.cMask = thisCond;


                    dat = mean(cat(3, obj.S{:}), 3);
                    [~, MaxIdx] = max(dat, [], 2);
                    [~, OrderedIdx] = sort(MaxIdx);


                    T = obj.TrialTime{1};
                    ax = subplot(obj.nArea+1, obj.nCondition+1, ii);

                    imagesc(ax, T, 1:obj.nUnits, dat(OrderedIdx, :));
                    xlabel(ax, 'Time [s]');
                    ylabel(ax, sprintf('Neurons %s', thisArea))
                    ax.YAxis.TickValues = [];

                    if aa == 1
                        title(ax, thisCond);
                    end

                    yl = ylim(ax);
                    hold(ax, "on");
                    plot(ax, [0 0], yl .* [.8 1.2], 'w', 'Tag', 'zscore');
                    ylim(ax, yl)
                    box(ax, 'off');
                    % colorbar(ax)

                    ii = ii + 1;
                end
            end
            % linkprop(f.Children,'CLim');

            %     if ii == 1 || ordered
            %         [v,i] = max(Zdata{ii}(1:unitS1-1,:),[],2);
            %         [~,idxRFA] = sort(i);
            %     end
            %     imagesc(ax,t-t(floor(numel(t)/2)),1:sum(~all(0 == Zdata{ii}(idxRFA,:),2)),Zdata{ii}(idxRFA(~all(isnan(Zdata{ii}(idxRFA,:)),2)),:));
            %
            %     title(uCond{ii});
            %     ax.YTickLabel = cellstr(num2str(idxRFA));
            %     ax.XAxis.Visible = false;
            %     hold on
            %     yl = ylim(ax);
            %     plot([0 0],yl .* [.8 1.2],'w');
            %     ylim(ax,yl)
            %     box off
            %     colorbar
            %
            %
            %     ax = subplot(2,numel(uCond),ii+numel(uCond));
            %     if ii == 1 || ordered
            %         [v,i] = max(Zdata{ii}(unitS1:end,:),[],2);
            %         [~,idxS1] = sort(i);
            %         idxS1 = idxS1 + unitS1-1;
            %     end
            %     imagesc(ax,t-t(floor(numel(t)/2)),1:size(Zdata{ii},1),Zdata{ii}(idxS1,:));
            %     xlabel(ax,'Time [ms]');
            %     ylabel(ax,'Neurons S1')
            %     ax.YTickLabel = cellstr(num2str(idxS1));
            %     hold on
            %     yl = ylim(ax);
            %     plot([0 0],yl .* [.8 1.2],'w');
            %     ylim(ax,yl)
            %     box off
            %     colorbar
            %
            %
            %
            % sgtitle(tankObj.Children(aa).Name);

            obj.cMask = BakCond;
            obj.aMask = BakArea;
        end

        function animate3(obj, maxT)
            if nargin < 2
                maxT = 40;
            end

            if not(isscalar(obj))
                warning("Array object ont yet supported.")
                return;
            end
            assert(isscalar(obj) && size(obj.aMask, 2) == 1, ...
                'NeuralEmbedding:PlotArea', 'animate3 requires one selected area.');
            state = obj.E;
            assert(all(cellfun(@(x)~isempty(x) && size(x, 1) >= 3, state(:))), ...
                'NeuralEmbedding:PlotRank', 'animate3 requires three fitted dimensions.');
            times = obj.TrialTime;
            assert(all(cellfun(@(t)isequal(t(:), times{1}(:)), times)), ...
                'NeuralEmbedding:TrialGrid', 'animate3 requires a shared physical time grid.');
            reducedE = cellfun(@(x)[x(1:3, :) nan(3, 1)], ...
                state, ...
                'UniformOutput', false);
            t = cellfun(@(t)[t(:)' nan], ...
                obj.TrialTime, ...
                'UniformOutput', false);
            nT = sum(obj.cMask);
            MaxLines = min(nT, maxT);
            % idx = randperm(nT,MaxLines);
            idx = findClosestN(reducedE, MaxLines);
            reducedE = reducedE(idx);
            AxLimits = [min([reducedE{:}], [], 2), max([reducedE{:}], [], 2)];

            t = t(idx);
            ax = axes(figure);
            ax.set("XLim", AxLimits(1, :), "YLim", AxLimits(2, :), "ZLim", AxLimits(3, :));
            for tr = 1:numel(t)
                anl(tr) = animatedline(ax, reducedE{tr}(1, 1), reducedE{tr}(2, 1), reducedE{tr}(3, 1));
                anl(tr).MaximumNumPoints = 50;
            end

            for tt = 1:numel(t{1})
                for tr = 1:numel(t)
                    anl(tr).addpoints(reducedE{tr}(1, tt), reducedE{tr}(2, tt), reducedE{tr}(3, tt));
                    % title(sprintf("%d",t(tt)));
                    pause(1/1500);
                end
            end
            % title(obj.Animal + " " +obj.Session)
            % xlabel('Dimension 1');ylabel('Dimension 2');zlabel('Dimension 3');
            % colorbar

            function idx = findClosestN(traj, N)
                m = median(cat(3, traj{:}), 3);
                % [dist,idx] = sort(cellfun(@(l) ...
                %     norm(l(:,1:end-1) - m(:,1:end-1)),traj));
                [dist, idx] = sort( ...
                    cellfun(@(l) ...
                    max(sum(l(:, 1:end-1) - m(:, 1:end-1), 2)), ...
                    traj) ...
                    );
                idx = idx(1:N);
            end


        end
        function g = plotEventDensity(obj, eventToPlot, nbins, npoints)
        % PLOTEVENTDENSITY Plot event-density estimates along normalized trial arclength.
        %
        %   G = PLOTEVENTDENSITY(OBJ)
        %   computes and plots event-density curves for all event labels in
        %   OBJ.Events.
        %
        %   G = PLOTEVENTDENSITY(OBJ, EVENTTOPLOT)
        %   plots only the requested event label(s).
        %
        %   G = PLOTEVENTDENSITY(OBJ, EVENTTOPLOT, NBINS)
        %   uses NBINS arclength bins to compute occupancy weights.
        %
        %   G = PLOTEVENTDENSITY(OBJ, EVENTTOPLOT, NBINS, NPOINTS)
        %   evaluates each kernel density on NPOINTS positions before plotting.
        %
        %   Inputs
        %   OBJ : scalar object or object array
        %       Object containing event, trial, and trajectory information.
        %
        %   EVENTTOPLOT : string, string array, cellstr, or "all"
        %       Event label(s) to plot. Default is "all".
        %
        %   NBINS : positive integer, default = 50
        %       Number of normalized arclength bins used during density
        %       computation.
        %
        %   NPOINTS : positive integer, default = 50
        %       Number of KDE evaluation points per event label.
        %
        %   Outputs
        %   G : gramm object or cell array
        %       GRAMM object used to draw the figure. If OBJ is an object array,
        %       G is returned as a cell array with one GRAMM object per element.
        %
        %   Description
        %   This function is a lightweight plotting wrapper around
        %   COMPUTEEVENTDENSITY. It computes event-density estimates and displays
        %   them as line plots using GRAMM, with one line per event label.
        %
        %   Notes
        %   - For object arrays, the function loops over objects and returns a cell
        %     array of GRAMM objects.
        %   - Invalid or insufficiently sampled event groups are skipped in the
        %     plot through finite-value masking.
        %   - For custom multi-session or cross-day visualizations, it is generally
        %     preferable to call COMPUTEEVENTDENSITY directly and build the plot
        %     separately.
        %
        %   Example
        %   g = obj.plotEventDensity("reward", 50, 100);
        %
        %   See also COMPUTEEVENTDENSITY, GRAMM
            if nargin < 2 || isempty(eventToPlot)
                eventToPlot = "all";
            end
            if nargin < 3 || isempty(nbins)
                nbins = 50;
            end
            if nargin < 4 || isempty(npoints)
                npoints = 50;
            end

            if ~isscalar(obj)
                nObj = numel(obj);
                g = cell(1, nObj);
                for oo = 1:nObj
                    g{oo} = obj(oo).plotEventDensity( ...
                        eventToPlot, nbins, npoints);
                end
                return
            end

            [f, xi, evtLbl] = obj.computeEventDensity(eventToPlot, nbins, npoints);

            if isempty(f) || isempty(xi) || isempty(evtLbl)
                g = [];
                return
            end

            tit = obj.Animal + " " + obj.Session;

            plotLbl = categorical(repelem(evtLbl(:), npoints, 1));
            xPlot = xi(:);
            yPlot = f(:);
            mask = isfinite(xPlot) & isfinite(yPlot);

            figure(Units = "normalized", Position = [0.05 0.25 0.4 0.5])

            g = gramm(x = xPlot(mask), y = yPlot(mask), color = plotLbl(mask));
            g.geom_line();
            g.set_names(x = "Normalized arclength", y = "Density", color = "events");
            g.set_title(tit);
            g.draw();
        end
    end

    %% Class data preview
    methods (Access = protected)
        function propgrp = getPropertyGroups(obj)
            if ~isscalar(obj)
                propgrp = getPropertyGroups@matlab.mixin.CustomDisplay(obj);
            else
                propList = struct('Animal', obj.Animal, ...
                    'Session', obj.Session, ...
                    'Units', obj.nUnits, ...
                    'Trials', obj.nTrial, ...
                    'Events', numel(obj.Events_), ...
                    'Trial_names', obj.UConditions, ...
                    'Areas', obj.UArea, ...
                    'Area_mask', obj.aMask_, ...
                    'Condition_mask', obj.cMask_);
                propgrp = matlab.mixin.util.PropertyGroup(propList);
            end
        end
        function sobj = saveobj(obj)
        %     % sobj = struct(obj);
        %     % sobj = rmfield(sobj, ...
        %     %     ["D","P","S","E","M"]);
        %     E_ = obj.E_;S_ = obj.S_; P_ = obj.P_;
        %     [obj.E_,obj.S_,obj.P_] = deal({});
            sobj = (obj);
            %     [obj.E_,obj.S_,obj.P_] = deal(E_,S_,P_);
        end

    end
    %% Usefull generic methods
    methods(Static)
        obj = fromSessionFit(session, fitRecord, varargin)
        function evts = absoluteToRelativeEvents(evts, namevalue)
        % ABSOLUTETORELATIVEEVENTS Convert event timestamps from absolute to relative time.
        %   EVTS = ABSOLUTETORELATIVEEVENTS(EVTS, 'trialStartReference', REF) subtracts
        %   each event's trial-start time from its Ts field, so that the
        %   returned struct has Ts values relative to the beginning of the
        %   trial (0 = trial alignment / trial start).
        %
        %   Inputs:
        %     evts            - struct array with fields Ts (absolute recording time),
        %                       name, trial, and optionally data. Events without a
        %                       valid Ts are discarded.
        %     trialStartReference - either:
        %                       * numeric vector (1 x nTrials) or (nTrials x 1) with
        %                         trial-start timestamps in the same absolute time base
        %                         as evts.Ts, or
        %                       * event name (char/string) present in evts. In this
        %                         modality, for each trial the first event with that
        %                         name is used as trial-start reference.
        %     inferTrialFromBounds - logical flag (default false). If true, and both
        %                       'trialstart' and 'trialend' events are present in evts,
        %                       missing/invalid trial assignments are inferred by
        %                       checking where each event Ts falls within those bounds.
        %
        %   Output:
        %     evts - same struct array with Ts converted to relative time.
        %
        %   Example:
        %     % Trial starts at t = 10, 20, 30 seconds
        %     trialStarts = [10 20 30];
        %     evt.Ts    = 22;   % absolute timestamp
        %     evt.name  = "reward";
        %     evt.trial = 2;    % belongs to trial 2 (started at t=20)
        %     evt.data  = [];
        %     evt = NeuralEmbedding.absoluteToRelativeEvents(evt, ...
        %         'trialStartReference', trialStarts);
        %     % evt.Ts is now 2 (= 22 - 20)
        %
        %   See also NeuralEmbedding.addEvents
            arguments
                evts                                   struct
                namevalue.inferTrialFromBounds   (1, 1) logical = false
                namevalue.trialStartReference    {NeuralEmbedding.mustBeNumArrayOrString}
                namevalue.trialToSkip            {mustBeNumeric} = []
            end

            evts = evts(:);  % normalise to column vector

            ff = fieldnames(evts);

            trialStartReference = namevalue.trialStartReference;
            inferTrialFromBounds = namevalue.inferTrialFromBounds;
            trialToSkip = namevalue.trialToSkip;

            if ~ismember('Ts', ff)
                evts = evts([]);
                return;
            end

            hasTs = arrayfun(@(e) isnumeric(e.Ts) && isscalar(e.Ts) && ...
                ~isempty(e.Ts) && isfinite(e.Ts), evts);
            evts = evts(hasTs);
            if isempty(evts)
                return;
            end

            if ~ismember('trial', ff)
                [evts.Trial] = deal([]);
                ff = fieldnames(evts);
            end

            if inferTrialFromBounds
                if ~ismember('Name', ff)
                    error('NeuralEmbedding:absoluteToRelativeEvents:invalidFields', ...
                        "Event structure must contain field 'Name' " + ...
                        "when inferTrialFromBounds is true.");
                end
                evtNames = string({evts.Name});
                isTrialStart = strcmpi(evtNames, 'BeginTrial');
                isTrialEnd = strcmpi(evtNames, 'EndTrial');
                if any(isTrialStart) && any(isTrialEnd)
                    tStart = [evts(isTrialStart).Ts];
                    tEnd = [evts(isTrialEnd).Ts];

                    % Handle simple boundary mismatches:
                    % 1) unmatched end at the beginning
                    while ~isempty(tStart) && ~isempty(tEnd) && tEnd(1) < tStart(1)
                        tEnd(1) = [];
                    end

                    % 2) unmatched start at the end
                    while ~isempty(tStart) && ~isempty(tEnd) && tStart(end) > tEnd(end)
                        tStart(end) = [];
                    end

                    % Pair remaining starts/ends
                    nBounds = min(numel(tStart), numel(tEnd));
                    tStart = tStart(1:nBounds);
                    tEnd = tEnd(1:nBounds);

                    % Keep only properly ordered pairs
                    validBounds = tEnd >= tStart;
                    tStart = tStart(validBounds);
                    tEnd = tEnd(validBounds);

                    if ~isempty(tStart)
                        for i = 1:numel(evts)
                            trial = evts(i).Trial;
                            hasValidTrial = isnumeric(trial) && isscalar(trial) && ...
                                ~isempty(trial) && isfinite(trial) && ...
                                trial >= 1 && mod(trial, 1) == 0;
                            if ~hasValidTrial
                                match = find(evts(i).Ts >= tStart & evts(i).Ts <= tEnd, 1, 'first');
                                if ~isempty(match)
                                    evts(i).Trial = match;
                                end  % fi ~isempty(match)
                            end  % fi ~hasValidTrial
                        end  % i
                    end  % fi ~isempty(tStart)
                end  % fi any(isTrialStart) && any(isTrialEnd)
            end  % fi inferTrialFromBounds

            correctTrialIdc = arrayfun(@(e) isnumeric(e.Trial) && ...
                isscalar(e.Trial) && ...
                ~isempty(e.Trial) && ...
                isfinite(e.Trial) && ...
                e.Trial >= 1 && ...
                mod(e.Trial, 1) == 0, ...
                evts);
            evts(~correctTrialIdc) = [];

            evtsToSkip = ismember([evts.Trial], trialToSkip);
            evts(evtsToSkip) = [];

            if isempty(trialStartReference)
                error('NeuralEmbedding:absoluteToRelativeEvents:missingTrialStartReference', ...
                    ['Missing trial-start reference. Provide ', ...
                    '''trialStartReference'' as numeric trial-start times ', ...
                    'or as an event name present in evts.']);
            end

            if isnumeric(trialStartReference)
                trialStartTimes = trialStartReference(:)';
            else
                if ~ismember('Name', ff)
                    error('NeuralEmbedding:absoluteToRelativeEvents:invalidFields', ...
                        'Event structure must contain fields Ts, Name, trial.');
                end

                refName = string(trialStartReference);
                if strlength(refName) == 0
                    error('NeuralEmbedding:absoluteToRelativeEvents:invalidTrialStartReference', ...
                        'trialStartReference event name must be non-empty.');
                end

                validTrialMask = arrayfun(@(e) isnumeric(e.Trial) && isscalar(e.Trial) && ...
                    ~isempty(e.Trial) && isfinite(e.Trial) && ...
                    e.Trial >= 1 && mod(e.Trial, 1) == 0, evts);
                if ~all(validTrialMask)
                    error('NeuralEmbedding:absoluteToRelativeEvents:invalidTrial', ...
                        ['All events must have a valid trial index to use ', ...
                        'an event name as trialStartReference.']);
                end

                allTrialIdx = [evts.Trial];
                nTrials = max(allTrialIdx);
                validTrials = setdiff(1:nTrials, trialToSkip);
                evtNames = string({evts.Name});
                isRefEvent = strcmp(evtNames, refName);
                trialStartTimes = nan(1, nTrials);
                for trial = validTrials
                    thisTrialIdx = allTrialIdx == trial;
                    idx = find(isRefEvent & thisTrialIdx, 1, 'first');
                    if isempty(idx)
                        warning('NeuralEmbedding:absoluteToRelativeEvents:missingTrialStartEvent', ...
                            'No event named %s found for trial %d.', char(refName), trial);
                        evts(thisTrialIdx) = [];
                        allTrialIdx(thisTrialIdx) = [];
                        isRefEvent(thisTrialIdx) = [];
                        continue;
                    end
                    trialStartTimes(trial) = evts(idx).Ts;
                end
            end

            nTrials = numel(trialStartTimes);
            for i = 1:numel(evts)
                trial = evts(i).Trial;
                if ~isnumeric(trial) || ~isscalar(trial) || isempty(trial) || ...
                    ~isfinite(trial) || trial < 1 || mod(trial, 1) ~= 0 || trial > nTrials
                    error('NeuralEmbedding:absoluteToRelativeEvents:invalidTrial', ...
                        'Event trial index is invalid or out of range [1, %d].', nTrials);
                end
                evts(i).Ts = evts(i).Ts - trialStartTimes(trial);
            end


        end

        function mustBeNumArrayOrString(x)
            if not(isnumeric(x) || ischar(x) || (isstring(x) && isscalar(x)))
                eidType = 'mustBeNumArrayOrString:notNumArrayOrString';
                msgType = 'Input must be a numeric array or a scalar string (or char vector).';
                error(eidType, msgType);
            end
        end

        % Gaussian kernel smoothing of data across time
        function Xs = smoother(X,kern,causal,gpu)
        %% SMOOTHER Smooth the data using a Gaussian kernel
        % This function smooths the data using a Gaussian kernel. The
        % parameters for the smoothing are stored in the properties of the object.
        %
        % Input:
        %   X - the data to be smoothed
        %   kern - the standard deviation of the Gaussian kernel in samples
        %   causal - whether to use causal or acausal smoothing
        %   binsize - the width of the bins in samples
        %   gpu - whether to use the GPU for the computation
        %
        % Returns:
        %   Xs - the smoothed data
        % Based on @ 2009 Byron Yu -- byronyu@stanford.edu

        if (kern == 0)
            Xs = X;
            return;
        end

        % Filter half length
        % Go 3 standard deviations out
        fltHL = ceil(3 * kern );

        % Length of flt is 2*fltHL + 1
        flt = normpdf(-fltHL : 1 : fltHL, 0, kern);

        if causal
            flt(1:fltHL) = 0;
        end

        if gpu
            flt = gpuArray(flt);
        end
        [n,T]         = size(X);

        % Normalize by sum of filter taps actually used
        nm = ones(n,1) * conv(ones(1, T),flt,"same");
        Xs = conv2(full(X), flt, "same") ./ nm;
    end

        function Z = mergestructs(x, y)
        % MERGESTRUCTS Combine fields, using Y when both inputs contain a field.
        %   Z = NeuralEmbedding.mergestructs(X, Y) preserves nonoverlapping X
        %   fields and then appends the fields and values from Y.

            Xnames = fieldnames(x);
            Ynames = fieldnames(y);

            XinY = ismember(Xnames, Ynames);

            Xvals = struct2cell(x);
            Yvals = struct2cell(y);

            Z = cell2struct(...
                [Xvals(~XinY); Yvals], ...
                [Xnames(~XinY); Ynames]);
        end
        function R2 = explainedVar(varargin)
        % EXPLAINEDVAR Compare covariance traces using the legacy pairwise rule.
        %   R2 = NeuralEmbedding.explainedVar(X, Y, ...) applies a size-based
        %   transpose heuristic, then compares trace(cov(Y))/trace(cov(X)).
        %   A ratio above one is clipped to one and its reciprocal is stored in
        %   the reverse entry; otherwise the reverse entry is set to one.
        %
        %   The diagonal remains zero. The output is not generally symmetric and
        %   is not a regression R-squared statistic. A failed size check warns and
        %   returns a 2-by-2 NaN matrix. Zero covariance traces have no special guard.

            sz1 = size(varargin{1});

            % Use the larger dimension as observations under the legacy heuristic.
            if sz1(1) < sz1(2)
                varargin{1} = varargin{1}';
                sz1 = fliplr(sz1);
            end  % fi

            % Warn and return NaNs when the size checks cannot match the inputs.
            for ii = 2:nargin
                if ~all(diag(...
                    sz1 == size(varargin{ii})' | fliplr(sz1) == size(varargin{ii})' ...\
                    ))
                    warning('Input sizes must be consistent');
                    R2 = nan(2);
                    return;
                elseif all(diag(fliplr(sz1) == size(varargin{ii})'))
                    varargin{ii} = varargin{ii}';
                end
            end  % ii

            R2 = zeros(nargin);

            for ii = 1:nargin-1
                X = varargin{ii};

                for jj = ii+1:nargin
                    Y = varargin{jj};

                    S = cov(X);
                    Srec = cov(Y);

                    % Compare total marginal variance, without fitting a prediction.
                    R2(ii, jj) = trace(Srec)/trace(S);

                    % Preserve the legacy directional clipping rule.
                    if R2(ii, jj) > 1
                        R2(jj, ii) = trace(S)/trace(Srec);
                        R2(ii, jj) = 1;
                    else
                        R2(jj, ii) = 1;
                    end  % fi
                end  % jj
            end  % ii

        end  % explainedVar

        function value = calledByBase()
        % CALLEDBYBASE Report whether the current stack has fewer than three frames.
        %   This is a stack-depth check, rather than a general caller-identity test.

            stack = dbstack('-completenames');
            value = numel(stack) < 3;
        end
        % Bins spike timestamps aligned to triggers and returns a cell per trial wrapping a sparse matrix.
        function [D, unitOrder, time] = makeSparseTrain(spikeTimes, unitIDs, triggers, window, binL, unitOrder)
        % Explicit row order is required, including silent matched units.
            assert(nargin >= 6, 'embedding:UnitOrder', ...
                'Supply unitOrder, including silent units; or use datareader.binSpikes.');
            if isempty(binL)
                binL = 0.001;
            end
            assert(numel(spikeTimes) == numel(unitIDs), 'embedding:Spikes', 'Spike IDs and times must agree.');
            unitOrder = string(unitOrder(:));
            ids = string(unitIDs(:));
            assert(numel(unique(unitOrder)) == numel(unitOrder) && all(ismember(ids, unitOrder)), ...
                'embedding:UnitOrder', 'Unit order must be unique and cover all spike IDs.');
            spikes = cell(numel(unitOrder), 1);
            for u = 1:numel(unitOrder)
                spikes{u} = spikeTimes(ids == unitOrder(u));
            end
            [D, time] = datareader.binSpikes(spikes, triggers, window, 1000*binL);
            D = cellfun(@sparse, D, 'UniformOutput', false);
        end

        function obj = loadobj(obj)
        % Cached trajectories and complete fitted models are serialized verbatim.
        % Loading never refits, reprojects or changes preprocessing.
        end

    end
end

function cumarc = cumulativeArclength(trajectory)
% cumulativeArclength Cumulative chord length along one latent trajectory.
%   cumarc = cumulativeArclength(trajectory)
%
%   trajectory is a dimensions-by-samples matrix, one trial of obj.E.
%   cumarc is an (nSamples-1)-by-1 vector: the running sum of Euclidean
%   distances between consecutive samples. This is the 'linear' method of
%   John D'Errico's arclength (deprecated/+metrics/+compute/arclength.m),
%   ported with the same arithmetic and the same input requirements.
    [nDims, nSamples] = size(trajectory);
    if nDims < 2
        error('ARCLENGTH:insufficientarguments', ...
            'Cumulative arclength needs at least two latent dimensions.');
    elseif nSamples < 2
        error('ARCLENGTH:improperpxorpy', ...
            'Cumulative arclength needs at least two samples per trial.');
    end

    % Rows are samples and columns are dimensions, as in the original.
    points = trajectory.';
    seglen = sqrt(sum(diff(points, [], 1).^2, 2)); %#ok<UDIM> keeps the original reductions
    cumarc = cumsum(seglen);
end
