function r = fail(r,status,code,message)
r.status=string(status); r.valid=false; r.value=NaN;
r.warnings(end+1)=struct('code',string(code),'message',string(message));
end
