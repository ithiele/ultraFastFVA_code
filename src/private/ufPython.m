function py = ufPython(py)
py = char(py);
if isempty(py), py = getenv('ULTRAFASTFVA_PYTHON'); end
if isempty(py), py = 'python3'; end
end
