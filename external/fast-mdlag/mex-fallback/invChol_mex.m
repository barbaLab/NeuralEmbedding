function varargout = invChol_mex(varargin) %#ok<STOUT,INUSD>
% INVCHOL_MEX NE-owned sentinel, outside the unmodified upstream subtree.
%   Upstream try/catch selects its MATLAB fallback. This prevents accidental
%   use of an unrelated globally installed binary when the pinned MEX is absent.
    error('embedding:MexUnavailable', 'Use the upstream MATLAB fallback.');
end
