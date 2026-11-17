function status = toolboxStatus(dependencies, products, licensed)
% TOOLBOXSTATUS Distinguish installed products from available licenses.
    status = dependencies;
    status.Installed = ismember(status.Name, string({products.Name}));
    status.Licensed = logical(licensed(:));
    status.Ready = status.Installed & status.Licensed;
end
