function propagon_export_rays(filename, rays, tx, rx, materials)
%PROPAGON_EXPORT_RAYS  Save MATLAB ray tracing results for Propagon.
%   PROPAGON_EXPORT_RAYS(FILENAME, RAYS, TX, RX) writes the comm.Ray objects
%   RAYS = raytrace(TX, RX, PM), a cell array with one row per transmitter and
%   one column per receiver, and the positions of the txsite and rxsite arrays
%   TX and RX to a MAT-file. Read it in Python with
%
%       sc = propagon.interop.load_matlab("rays.mat", scene="scene.glb")
%
%   The path loss and phase stored in the rays are used. They belong to the
%   antennas of TX and RX ("isotropic" antennas are unpolarized in MATLAB).
%
%   PROPAGON_EXPORT_RAYS(..., MATERIALS) computes path loss and phase again
%   with raypl for vertically polarized isotropic antennas, which is what
%   Propagon stores. MATERIALS is passed on as raypl's ReflectionMaterials
%   ("concrete", or a 2-by-1 matrix of permittivity and conductivity). Use this
%   for scenes with one surface material and rays without diffraction.
%
%   TX and RX may also be 3-by-N matrices of positions, in the coordinate
%   system of the rays ([x; y; z] or [latitude; longitude; height]).
if nargin < 5, materials = []; end
if ~iscell(rays), rays = {rays}; end
[nt, nr] = size(rays);
every = [rays{:}];
m = numel(every);
d.format = 'propagon-matlab-rays-1';
d.tx = positions(tx, rays, true);
d.rx = positions(rx, rays, false);
if size(d.tx, 2) ~= nt || size(d.rx, 2) ~= nr
    error('propagon:size', 'RAYS must have one row per transmitter and one column per receiver.');
end
d.coordinates = 'cartesian';
if m > 0, d.coordinates = lower(char(every(1).CoordinateSystem)); end
depth = 1;
for k = 1:m
    if ~every(k).LineOfSight, depth = max(depth, numel(every(k).Interactions)); end
end
d.frequency = zeros(1, m);  d.path_loss = zeros(1, m);  d.phase_shift = zeros(1, m);
d.delay = zeros(1, m);      d.aod = zeros(2, m);        d.aoa = zeros(2, m);
d.path_tx = zeros(1, m);    d.path_rx = zeros(1, m);
d.types = zeros(depth, m);  d.points = nan(3, depth, m);
k = 0;
for r = 1:nr
    for t = 1:nt
        for ray = rays{t, r}
            k = k + 1;
            d.path_tx(k) = t;
            d.path_rx(k) = r;
            d.frequency(k) = ray.Frequency;
            d.delay(k) = ray.PropagationDelay;
            d.aod(:, k) = ray.AngleOfDeparture(:);
            d.aoa(:, k) = ray.AngleOfArrival(:);
            if isempty(materials)
                d.path_loss(k) = ray.PathLoss;
                d.phase_shift(k) = ray.PhaseShift;
            elseif ~ray.LineOfSight && ~all(strcmpi({ray.Interactions.Type}, 'Reflection'))
                error('propagon:materials', ['MATLAB can compute the loss again only for reflected rays. ', ...
                    'Leave out MATERIALS, or trace without diffraction.']);
            else
                [d.path_loss(k), d.phase_shift(k)] = raypl(ray, 'ReflectionMaterials', materials, ...
                    'TransmitterPolarization', 'V', 'ReceiverPolarization', 'V');
            end
            if ~ray.LineOfSight
                for i = 1:numel(ray.Interactions)
                    d.types(i, k) = code(ray.Interactions(i).Type);
                    d.points(:, i, k) = ray.Interactions(i).Location(:);
                end
            end
        end
    end
end
save(filename, '-struct', 'd', '-v7');
end

function c = code(type)
switch lower(char(type))
    case 'reflection',   c = 1;
    case 'diffraction',  c = 2;
    case 'scattering',   c = 3;
    case 'transmission', c = 9;
    otherwise, error('propagon:type', 'Unknown interaction type "%s".', char(type));
end
end

function p = positions(sites, rays, is_tx)
% Antenna positions: the end points of the rays, otherwise the sites.
if isnumeric(sites), p = sites; return; end
n = numel(sites);
p = nan(3, n);
for k = 1:n
    if is_tx, c = [rays{k, :}]; else, c = [rays{:, k}]; end
    if ~isempty(c)
        if is_tx, q = c(1).TransmitterLocation; else, q = c(1).ReceiverLocation; end
        p(:, k) = q(:);
    elseif strcmpi(char(sites(k).CoordinateSystem), 'cartesian')
        p(:, k) = sites(k).AntennaPosition(:);
    end                                  % geographic without rays: left out by the reader
end
end
