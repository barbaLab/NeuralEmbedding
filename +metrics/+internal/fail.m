function r = fail(r, status, code, message)
% FAIL Mark an unavailable metric with an explicit status, reason, and NaN value.
    r.status = string(status);
    r.valid = false;
    r.value = NaN;
    r.warnings(end+1) = struct('code', string(code), 'message', string(message));
end
