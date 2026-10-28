function pool = startPool(workers)
% STARTPOOL Session-local process limit; never change or save the user's profile.
    cluster = parcluster('Processes');
    if cluster.NumWorkers < workers
        cluster.NumWorkers = workers;
    end
    pool = parpool(cluster, workers);
end
