function info = ufLoadResult(f)
r = load(f); r = r.result;
info = struct();
fn = fieldnames(r);
for k = 1:numel(fn)
    v = r.(fn{k});
    if (isnumeric(v) || islogical(v)) && isvector(v) && numel(v) > 1, v = v(:); end
    info.(fn{k}) = v;
end
info.rxns = cellstr(info.rxns); info.rxns = info.rxns(:);
info.passes = jsondecode(info.passes_json); info = rmfield(info, 'passes_json');
end
