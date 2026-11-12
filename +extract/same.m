function tf = same(a, b)
% same Compare population identities, allowing bin-width arithmetic roundoff.
    tf = isstruct(a) && isscalar(a) && isstruct(b) && isscalar(b) && ...
        isfield(a, 'binWidthMs') && isfield(b, 'binWidthMs') && ...
        abs(a.binWidthMs-b.binWidthMs) < 1e-8;
    if tf
        a.binWidthMs = b.binWidthMs;
        tf = isequaln(orderfields(a), orderfields(b));
    end
end
