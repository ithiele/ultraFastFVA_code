function [minFlux, maxFlux, info] = ultraFastFVA(model, varargin)
% ultraFastFVA  Flux variability analysis of a COBRA model with ultraFastFVA (Python + Gurobi).
%
%   [minFlux, maxFlux, info] = ultraFastFVA(model)
%   [minFlux, maxFlux, info] = ultraFastFVA(model, 'rxnNameList', {'EX_glc_D[e]', ...}, 'workers', 28, ...)
%
% INPUT
%   model   COBRA Toolbox model: S, lb, ub, rxns; optionally C, d, dsense (coupling constraints C*v <=/>= 0),
%           b and csense (must be zero and all 'E'). The FVA is over the whole feasible set
%           {S*v = 0, C*v <=/>= 0, lb <= v <= ub}: there is no optPercentage. To fix growth, set the bounds of the
%           biomass reaction(s), e.g. model.lb(j) = 1; model.ub(j) = 1.
%
% OPTIONAL NAME/VALUE PAIRS (defaults in brackets)
%   'rxnNameList'    reactions to analyse; minFlux/maxFlux then follow this order [all reactions]
%   'outDir'         folder for the run, the model file and the log [fullfile(pwd, 'ultraFastFVA_out')]
%   'run'            run name; results in <outDir>/<run> ['fva']
%   'workers'        parallel worker processes [CPU count minus 4]
%   'lpTimeLimit'    seconds per LP, first pass [120]
%   'retryTimeLimit' seconds per LP in the one retry pass; 0 = no retry pass [300]
%   'storeVectors'   keep the flux vector of every LP [true]
%   'storeDuals'     keep Pi and RC of every LP (needs storeVectors) [true]
%   'boundMap'       reactions the bounds force to zero get [0, 0] without an LP [true]
%   'reuse'          folder of an earlier run on the same network to reuse [none]
%   'reuseBelow'     folder of an earlier run on this network without the reactions appended at its end, under the same or
%                    tighter bounds (e.g. Harvey without added demands); with 'reuse', ends both agree on need no LP [none]
%   'resume'         continue an interrupted run of the same name [false]
%   'python'         Python with gurobipy, numpy, scipy [getenv('ULTRAFASTFVA_PYTHON'), else 'python3']
%   'verbose'        show the solver log [true]
%
% OUTPUT
%   minFlux, maxFlux  ranges; NaN where an end could not be resolved (see info.status_min / status_max, Gurobi codes)
%   info              everything ultrafastfva.load_result returns (run_dir, wall_s, unresolved, derived_from, ...)
%
% Gurobi must be licensed for that Python (GRB_LICENSE_FILE is passed on from MATLAB's environment).
%
% Five questions
% 1. What is this for? FVA with ultraFastFVA from the COBRA Toolbox, in the same call shape as fastFVA.
% 2. Why this way? It saves the model, calls ultrafastfva.py through system() and loads the result. The method lives in
%    one place (Python); MATLAB's pyenv was rejected because it runs Python inside the MATLAB process, where the
%    worker processes fva_warm.py starts are unreliable, and a crash would take MATLAB down.
% 3. Depends on: ultrafastfva.py and fva_warm.py in the same folder as this file, the helpers in private/; Python with gurobipy. No toolbox.
% 4. Assumptions / risks: the model is saved as -v7 MAT, which scipy can read; a single variable above 2 GB cannot be
%    saved that way, so a model of that size must be passed to ultrafastfva.py as its own .mat file. Repeated reaction
%    ids are allowed (Harvey has 726), but not in 'rxnNameList', where the name would be ambiguous. Nothing is deleted after the run: vectors and duals stay in <outDir>/<run> (they can be large; turn
%    them off with 'storeVectors', false for big models).
% 5. How would we know it's working? test_ultraFastFVA.m compares its ranges with the Python run of the same model.

p = inputParser;
p.addParameter('rxnNameList', {}, @(x) iscell(x) || ischar(x) || isstring(x));
p.addParameter('outDir', fullfile(pwd, 'ultraFastFVA_out'), @(x) ischar(x) || isstring(x));
p.addParameter('run', 'fva', @(x) ischar(x) || isstring(x));
p.addParameter('workers', [], @(x) isempty(x) || (isnumeric(x) && x >= 1));
p.addParameter('lpTimeLimit', 120, @isnumeric);
p.addParameter('retryTimeLimit', 300, @isnumeric);
p.addParameter('storeVectors', true, @islogical);
p.addParameter('storeDuals', true, @islogical);
p.addParameter('boundMap', true, @islogical);
p.addParameter('reuse', '', @(x) ischar(x) || isstring(x));
p.addParameter('reuseBelow', '', @(x) ischar(x) || isstring(x));
p.addParameter('resume', false, @islogical);
p.addParameter('python', '', @(x) ischar(x) || isstring(x));
p.addParameter('verbose', true, @islogical);
p.parse(varargin{:}); o = p.Results;

outDir = char(o.outDir); run = char(o.run);
if ~exist(outDir, 'dir'), mkdir(outDir); end
py = ufPython(o.python);
inFile = fullfile(outDir, [run '_input.mat']);
ufSaveModel(model, inFile);
resFile = fullfile(outDir, [run '_result.mat']);
if exist(resFile, 'file'), delete(resFile); end   % only the hand-over file, never the run itself

args = sprintf(' fva %s %s --run %s --lp-time-limit %g --retry-time-limit %g --mat-out %s', ...
    ufq(inFile), ufq(outDir), ufq(run), o.lpTimeLimit, o.retryTimeLimit, ufq(resFile));
if ~isempty(o.workers), args = [args sprintf(' --workers %d', o.workers)]; end
rxnList = cellstr(o.rxnNameList);
if ~isempty(rxnList) && ~isempty(rxnList{1})
    [u, ~, k] = unique(model.rxns); dupNames = u(accumarray(k, 1) > 1);
    amb = intersect(rxnList, dupNames);
    if ~isempty(amb), error('ultraFastFVA:rxns', 'occur more than once in model.rxns (results are by position; run all reactions): %s', strjoin(amb(1:min(5, end)), ', ')); end
    missing = setdiff(rxnList, model.rxns);
    if ~isempty(missing), error('ultraFastFVA:rxns', 'not in model.rxns: %s', strjoin(missing(1:min(5, end)), ', ')); end
    rf = fullfile(outDir, [run '_rxnNameList.txt']);
    fid = fopen(rf, 'w'); fprintf(fid, '%s\n', rxnList{:}); fclose(fid);
    args = [args ' --rxns ' ufq(rf)];
else
    rxnList = {};
end
if ~o.storeVectors, args = [args ' --no-vectors']; end
if ~o.storeDuals || ~o.storeVectors, args = [args ' --no-duals']; end
if ~o.boundMap, args = [args ' --no-bound-map']; end
if strlength(o.reuse) > 0, args = [args ' --reuse ' ufq(char(o.reuse))]; end
if strlength(o.reuseBelow) > 0, args = [args ' --reuse-below ' ufq(char(o.reuseBelow))]; end
if o.resume, args = [args ' --resume']; end
if ~o.verbose, args = [args ' --quiet']; end

ufCall(py, args, o.verbose);
info = ufLoadResult(resFile);
if isempty(rxnList)
    minFlux = info.fmin; maxFlux = info.fmax;
else                                   % follow the order of rxnNameList, as fastFVA does
    [~, j] = ismember(rxnList(:), info.rxns);
    minFlux = info.fmin(j); maxFlux = info.fmax(j);
end
end
