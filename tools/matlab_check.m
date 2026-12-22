function matlab_check(folder)
%MATLAB_CHECK  The MATLAB part of tools/matlab_check.py.
%   Every part runs even if another one fails; errors go to result.mat.
here = fileparts(mfilename('fullpath'));
addpath(fullfile(here, '..', 'propagon', 'interop', 'matlab'));
c = load(fullfile(folder, 'case.mat'));
out = struct('release', ['R' version('-release')]);
parts = {@names, @waveform, @scenario, @profiles, @custom_profile, @trace_image, @trace_sbr, @trace_diffraction, @rays_in, @ray_channel};
for k = 1:numel(parts)
    name = func2str(parts{k});
    try
        out.(name) = parts{k}(folder, c);
        fprintf('%s: ran\n', name);
    catch e
        out.(name) = struct('error', getReport(e, 'extended', 'hyperlinks', 'off'));
        fprintf('%s: %s\n', name, out.(name).error);
    end
end
save(fullfile(folder, 'result.mat'), '-struct', 'out', '-v7');
end

function r = names(~, ~)
% which material names comm.Ray takes
r.accepted = '';
for name = {'', "", 'unknown', 'custom', 'concrete'}
    try
        list = struct('Type', 'Reflection', 'Location', [1; 1; 0], 'MaterialName', name{1});
        comm.Ray('PathSpecification', 'Locations', 'TransmitterLocation', [0; 0; 1], 'ReceiverLocation', [2; 2; 1], ...
            'LineOfSight', false, 'Interactions', list);
        r.accepted = [r.accepted class(name{1}) ':' char(name{1}) ' '];
    catch e
        fprintf('MaterialName "%s" (%s): %s\n', char(name{1}), class(name{1}), e.message);
    end
end
end

function r = waveform(folder, c)
file = fullfile(folder, 'channel.mat');
r.y = propagon_apply_channel(c.x, c.fs, file);
r.H = propagon_channel_grid(file, 30e3, 24);
end

function r = scenario(folder, ~)
s = propagon_read_scenario(fullfile(folder, 'city.pgs'), 1);
r.paths = s.paths;
r.rx = s.devices(2).positions;
end

function r = profiles(folder, ~)
% Propagon's TR 38.901 profile as a custom one against the toolbox's own, same seed
names = {'CDL_A', 'CDL_D', 'TDL_A', 'TDL_D'};
for k = 1:numel(names)
    type = names{k}(1:3);
    a = propagon_nr_channel(fullfile(folder, [names{k} '.mat']), type);
    if strcmp(type, 'CDL'), b = nrCDLChannel; else, b = nrTDLChannel; end
    b.DelayProfile = [type '-' names{k}(5)];
    b.DelaySpread = 100e-9;
    b.MaximumDopplerShift = a.MaximumDopplerShift;
    if strcmp(type, 'CDL'), b.CarrierFrequency = a.CarrierFrequency; end
    q.custom = one(a);
    q.toolbox = one(b);
    r.(names{k}) = q;
end
end

function q = one(channel)
channel.SampleRate = 30.72e6;
channel.Seed = 7;
i = info(channel);
if isa(channel, 'nrCDLChannel'), nt = i.NumInputSignals; else, nt = i.NumTransmitAntennas; end
[~, g] = channel(complex(ones(30720, nt)));
q.delays = i.PathDelays;
q.gains = i.AveragePathGains;
q.path_gains = g(1:1000:end, :, :, :);
end

function r = custom_profile(folder, ~)
% profile of traced paths
for type = {'CDL', 'TDL'}
    ch = propagon_nr_channel(fullfile(folder, 'channel.mat'), type{1});
    q = one(ch);
    r.(type{1}) = rmfield(q, 'path_gains');
end
end

function r = trace_image(folder, c)
r = trace(folder, c, 'image', {'Method', 'image', 'MaxNumReflections', 2, 'MaxRelativePathLoss', Inf}, true);
end

function r = trace_sbr(folder, c)
r = trace(folder, c, 'sbr', {'Method', 'sbr', 'MaxNumReflections', 2, 'AngularSeparation', 'low', ...
    'MaxRelativePathLoss', Inf}, true);
end

function r = trace_diffraction(folder, c)
r = trace(folder, c, 'diffraction', {'Method', 'sbr', 'MaxNumReflections', 0, 'MaxNumDiffractions', 1, ...
    'AngularSeparation', 'low', 'MaxRelativePathLoss', Inf}, true);
end

function r = trace(folder, c, name, options, vertical)
[tx, rx] = sites(c);
map = triangulation(double(c.faces), c.vertices);
pm = propagationModel('raytracing', 'CoordinateSystem', 'cartesian', 'SurfaceMaterial', 'custom', ...
    'SurfaceMaterialPermittivity', c.permittivity, 'SurfaceMaterialConductivity', c.conductivity, options{:});
started = tic;
rays = raytrace(tx, rx, pm, 'Map', map);
r.seconds = toc(started);
r.count = cellfun(@numel, rays);
propagon_export_rays(fullfile(folder, ['rays_' name '_raw.mat']), rays, tx, rx);
if strcmp(name, 'diffraction')
    one = [rays{:}];
    one = one(~[one.LineOfSight]);
    disp(one(1)), disp(one(1).Interactions(1))
end
if vertical
    propagon_export_rays(fullfile(folder, ['rays_' name '.mat']), rays, tx, rx, [c.permittivity; c.conductivity]);
end
end

function [tx, rx] = sites(c)
tx = txsite('cartesian', 'AntennaPosition', c.tx, 'TransmitterFrequency', c.fc);
rx = rxsite('cartesian', 'AntennaPosition', c.rx);
end

function r = rays_in(folder, c)
% Propagon's paths as comm.Ray objects; MATLAB computes their loss and phase again
rays = propagon_import_rays(fullfile(folder, 'from_propagon.mat'));
all = [rays{:}];
r.loss = [all.PathLoss];
r.phase = [all.PhaseShift];
r.delay = [all.PropagationDelay];
r.aod = [all.AngleOfDeparture];
r.aoa = [all.AngleOfArrival];
for k = 1:numel(all)
    [r.loss_again(k), r.phase_again(k)] = raypl(all(k), 'ReflectionMaterials', [c.permittivity; c.conductivity], ...
        'TransmitterPolarization', 'V', 'ReceiverPolarization', 'V');
end
propagon_export_rays(fullfile(folder, 'back.mat'), rays, c.tx, c.rx);
end

function r = ray_channel(folder, c)
% tones through comm.RayTracingChannel: its frequency response for one link
rays = propagon_import_rays(fullfile(folder, 'from_propagon.mat'));
[tx, rx] = sites(c);
fs = 100e6;
n = (0:4095).';
for k = 1:numel(c.tones)
    ch = comm.RayTracingChannel(rays{1, 1}, tx(1), rx(1));
    ch.SampleRate = fs;
    ch.NormalizeImpulseResponses = false;
    ch.NormalizeChannelOutputs = false;
    if k == 1, r.info = evalc('disp(info(ch))'); end
    x = exp(2j * pi * c.tones(k) / fs * n);
    y = ch(x);
    r.y(:, k) = y(2001:2100, 1);
    r.x(:, k) = x(2001:2100);
end
end
