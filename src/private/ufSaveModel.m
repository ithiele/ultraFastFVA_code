function ufSaveModel(model, f)
need = {'S', 'lb', 'ub', 'rxns'};
for k = 1:numel(need)
    if ~isfield(model, need{k}), error('ultraFastFVA:model', 'model has no field %s', need{k}); end
end
m = struct('S', sparse(double(model.S)), 'lb', double(model.lb(:)), 'ub', double(model.ub(:)), 'rxns', {model.rxns(:)});
opt = {'C', 'd', 'dsense', 'b', 'csense'};
for k = 1:numel(opt)
    if isfield(model, opt{k}) && ~isempty(model.(opt{k}))
        v = model.(opt{k}); if issparse(v) || isnumeric(v), v = double(v); end
        m.(opt{k}) = v;
    end
end
if isfield(m, 'C'), m.C = sparse(m.C); end
model = m; %#ok<NASGU>   saved under the name 'model'
save(f, 'model', '-v7');
end
