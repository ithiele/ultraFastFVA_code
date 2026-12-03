function st = ufCall(py, args, verbose, okCodes)
if nargin < 4, okCodes = 0; end
here = fileparts(fileparts(mfilename('fullpath')));   % private/ sits inside the wrapper folder
script = fullfile(here, 'ultrafastfva.py');
if ~exist(script, 'file'), error('ultraFastFVA:setup', 'ultrafastfva.py not found in %s', here); end
cmd = [ufq(py) ' -W ignore ' ufq(script) args];
if verbose, [st, out] = system(cmd, '-echo'); else, [st, out] = system(cmd); end
if ~ismember(st, okCodes)
    error('ultraFastFVA:run', 'ultrafastfva.py failed (exit %d):\n%s', st, out(max(1, end - 2000):end));
end
end
