function [rays, d] = propagon_import_rays(filename)
%PROPAGON_IMPORT_RAYS  Propagon paths as MATLAB comm.Ray objects.
%   RAYS = PROPAGON_IMPORT_RAYS(FILENAME) reads a MAT-file written by
%   propagon.interop.save_matlab and returns a cell array of comm.Ray objects
%   with one row per transmitter and one column per receiver, as raytrace does.
%   Use them with comm.RayTracingChannel, plot, or your own code. Path loss and
%   phase shift are the vertical to vertical ones of Propagon. With polarized
%   antennas comm.RayTracingChannel computes the loss of reflections again from
%   the MaterialName of each interaction, MATLAB's closest one to the surface.
%   Give the sites vertically polarized antennas for Propagon's gains: MATLAB's
%   "isotropic" antennas are unpolarized, which changes every reflection. The
%   object's frequency response is Propagon's with the frequency axis mirrored
%   (MATLAB's phases run the other way); propagon_apply_channel keeps the axis.
%
%   [RAYS, D] = PROPAGON_IMPORT_RAYS(FILENAME) also returns the file's content.
%   D.field (2-by-2-by-paths) holds the full complex field matrix of every path
%   (rows: arrival theta, phi; columns: departure theta, phi; time convention
%   exp(+j*2*pi*f*t), without the propagation phase).
d = load(filename);
if ~isfield(d, 'format') || ~strcmp(d.format, 'propagon-matlab-rays-1')
    error('propagon:format', '%s was not written by propagon.interop.save_matlab.', filename);
end
rays = cell(size(d.tx, 2), size(d.rx, 2));
names = {'Reflection', 'Diffraction'};
named = false;
for k = 1:numel(d.delay)
    t = d.path_tx(k);
    r = d.path_rx(k);
    types = d.types(:, k);
    n = sum(types ~= 0);
    common = {'CoordinateSystem', 'Cartesian', 'Frequency', d.frequency(k), 'PathLossSource', 'Custom', ...
        'PathLoss', d.path_loss(k), 'PhaseShift', d.phase_shift(k)};
    if any(types(1:n) > 2)               % comm.Ray knows no scattering: keep delay and angles
        ray = comm.Ray('PathSpecification', 'Delay and angles', 'PropagationDelay', d.delay(k), ...
            'AngleOfDeparture', d.aod(:, k), 'AngleOfArrival', d.aoa(:, k), common{:});
    elseif n == 0
        ray = comm.Ray('PathSpecification', 'Locations', 'TransmitterLocation', d.tx(:, t), ...
            'ReceiverLocation', d.rx(:, r), 'LineOfSight', true, common{:});
    else
        list = struct('Type', names(types(1:n)), 'Location', num2cell(d.points(:, 1:n, k), 1));
        place = {'PathSpecification', 'Locations', 'TransmitterLocation', d.tx(:, t), ...
            'ReceiverLocation', d.rx(:, r), 'LineOfSight', false};
        if isfield(d, 'materials')
            surface = d.material_names(d.materials(1:n, k));
        else
            surface = repmat({'concrete'}, 1, n);
        end
        if named                         % newer releases ask for the material's name as well
            [list.MaterialName] = surface{:};
        end
        try
            ray = comm.Ray(place{:}, 'Interactions', list, common{:});
        catch e
            if named || isempty(strfind(e.message, 'MaterialName')), rethrow(e); end %#ok<STREMP>
            named = true;
            [list.MaterialName] = surface{:};
            ray = comm.Ray(place{:}, 'Interactions', list, common{:});
        end
    end
    rays{t, r} = [rays{t, r}, ray];
end
end
