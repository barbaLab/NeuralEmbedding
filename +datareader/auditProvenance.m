function audit = auditProvenance(T, U)
% AUDITPROVENANCE Gate scientific uses independently of numerical completion.
%   Unknown chronology blocks chronological tests, but does not invalidate
%   grouped CV when physical identity and nonoverlap are evidenced. Explicit
%   false assertions block the affected analysis; unknowns stay provisional.
    T = datareader.trialManifest(T);
    S = T(T.selected_for_neural, :);
    if nargin < 2
        U = table();
    end
    analysis = ["neural_cv";"chronological_cv";"joint";"transfer"];
    status = repmat("validated", 4, 1);
    reasons = strings(4, 1);
    requirements = { ["identity", "overlap"], ["identity", "overlap", "chronology"], ...
        ["identity", "overlap", "sync"], ["identity", "overlap"] };
    for a = 1:4
        if isempty(S)
            status(a) = "blocked";
            reasons(a) = "NO_ELIGIBLE_TRIALS";
            continue;
        end
        for f = requirements{a}
            v = S.(f+"_verified");
            if any(v == "false")
                status(a) = "blocked";
                reasons(a) = reasons(a)+upper(f)+"_FALSE;";
            elseif any(v == "unknown")
                if status(a) ~= "blocked"
                    status(a) = "provisional";
                end
                reasons(a) = reasons(a)+upper(f)+"_UNKNOWN;";
            end
        end
    end
    % Any supplied overlapping windows contradict separation across trial groups.
    for j = 1:height(S)
        other = S.animal_id == S.animal_id(j) & S.session_id == S.session_id(j) & ...
            S.window_start_time < S.window_end_time(j) & S.window_end_time > S.window_start_time(j);
        bad = other & S.trial_group_id ~= S.trial_group_id(j);
        if any(bad)
            status(:) = "blocked";
            reasons(:) = reasons+"OVERLAPPING_WINDOWS_CROSS_GROUPS;";
            break;
        end
    end
    if ~isempty(U)
        U = datareader.unitManifest(U);
        if any(U.tracking_verified == "false")
            status(4) = "blocked";
            reasons(4) = reasons(4)+"TRACKING_FALSE;";
        elseif any(U.tracking_verified == "unknown")
            if status(4) ~= "blocked"
                status(4) = "provisional";
            end
            reasons(4) = reasons(4)+"TRACKING_UNKNOWN;";
        end
    else
        if status(4) ~= "blocked"
            status(4) = "provisional";
        end
        reasons(4) = reasons(4)+"NO_UNIT_MANIFEST;";
    end
    audit = table(analysis, status, reasons, 'VariableNames', {'analysis', 'provenance_status', 'reason'});
end
