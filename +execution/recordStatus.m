function status = recordStatus(record, current, parentStatus)
% RECORDSTATUS Whether a stored record still describes the data (NE-SPEC-005, section 3).
%   STATUS = execution.recordStatus(RECORD, CURRENT, PARENTSTATUS) returns:
%     "unverifiable" - RECORD was made under another MATLAB release or
%                      platform, where hashes are not comparable, or a
%                      parent is unverifiable;
%     "stale"        - CURRENT, the fingerprints recomputed from the data
%                      now (execution.recordInputs, same fields as
%                      RECORD.inputs), differ, or a parent is stale;
%     "current"      - otherwise.
%   PARENTSTATUS lists the statuses of RECORD's parents (default none).
%   Status is computed on read and never stored in a record.
%
%   See also execution.record, execution.recordInputs.
    if nargin < 3
        parentStatus = strings(1, 0);
    end
    parentStatus = string(parentStatus);
    if ~isequal(record.environment, execution.internal.environment())
        status = "unverifiable";
    elseif ~isequaln(record.inputs, current) || any(parentStatus == "stale")
        status = "stale";
    elseif any(parentStatus == "unverifiable")
        status = "unverifiable";
    else
        status = "current";
    end
end
