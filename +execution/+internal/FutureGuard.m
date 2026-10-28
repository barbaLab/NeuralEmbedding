classdef FutureGuard < handle
    % FUTUREGUARD Keeps asynchronous work cancellable during stack unwinding.
    properties
        Futures = []
    end
    methods
        function cancel(obj)
            if ~isempty(obj.Futures)
                cancel(obj.Futures);
            end
        end
    end
end
