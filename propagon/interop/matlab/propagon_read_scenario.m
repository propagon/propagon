function s = propagon_read_scenario(filename, link)
%PROPAGON_READ_SCENARIO  Read a Propagon scenario file (.pgs).
%   S = PROPAGON_READ_SCENARIO(FILENAME) returns a struct with the manifest
%   (S.manifest: name, place, carriers, links, ...), the devices
%   (S.devices(k).name, .positions as 3-by-N, ...) and the names of all links.
%
%   S = PROPAGON_READ_SCENARIO(FILENAME, K) also reads the paths of link K to
%   S.paths, a struct of arrays with one column or page per path:
%   delay (s), a (2-by-2 field matrix without propagation phase), dod and doa
%   (unit vectors), tx and rx (device numbers from 1), and the other arrays of
%   the file, with the last dimension running over paths.
folder = tempname;
mkdir(folder);
cleanup = onCleanup(@() rmdir(folder, 's'));
unzip(filename, folder);
s.manifest = jsondecode(fileread(fullfile(folder, 'manifest.json')));
if ~strcmp(s.manifest.format, 'propagon-scenario')
    error('propagon:format', '%s is not a Propagon scenario file.', filename);
end
m = s.manifest;
s.devices = struct('name', {}, 'role', {}, 'positions', {}, 'orientations', {}, 'velocities', {});
roles = {'tx', 'rx'};
for q = 1:2
    sets = aslist(m.([roles{q} '_sets']));
    for k = 1:numel(sets)
        base = fullfile(folder, 'devices', roles{q}, sets{k}.name);
        s.devices(end + 1) = struct('name', sets{k}.name, 'role', roles{q}, ...
            'positions', readnpy(fullfile(base, 'positions.npy')), ...
            'orientations', readnpy(fullfile(base, 'orientations.npy')), ...
            'velocities', readnpy(fullfile(base, 'velocities.npy')));
    end
end
links = aslist(m.links);
s.links = cellfun(@(l) l.key, links, 'UniformOutput', false);
if nargin < 2, return; end
l = links{link};
base = fullfile(folder, strrep(l.key, '/', filesep));
files = dir(fullfile(base, '*.npy'));
for k = 1:numel(files)
    s.paths.(files(k).name(1:end - 4)) = readnpy(fullfile(base, files(k).name));
end
s.paths.a = permute(s.paths.a, [2 1 3]);     % rows: arrival theta, phi; columns: departure
s.paths.fc = l.fc;
offsets = double(s.paths.offsets(:).');      % paths of transmitter t and receiver r are consecutive
nr = 0;
for k = 1:numel(s.devices)
    if strcmp(s.devices(k).role, 'rx') && strcmp(s.devices(k).name, l.rx_set)
        nr = size(s.devices(k).positions, 2);
    end
end
owner = zeros(1, offsets(end));
for k = 1:numel(offsets) - 1
    owner(offsets(k) + 1:offsets(k + 1)) = k - 1;
end
s.paths.tx = floor(owner / nr) + 1;
s.paths.rx = mod(owner, nr) + 1;
s.paths = rmfield(s.paths, 'offsets');
end

function c = aslist(x)
if iscell(x), c = x; else, c = num2cell(x); end
end

function a = readnpy(file)
% NumPy .npy file; the dimensions come out in reverse order.
id = fopen(file, 'r', 'ieee-le');
if id < 0, error('propagon:file', 'Cannot open %s.', file); end
closer = onCleanup(@() fclose(id));
magic = fread(id, 8, 'uint8').';
if ~isequal(magic(1:6), [147 double('NUMPY')])
    error('propagon:npy', '%s is not a .npy file.', file);
end
if magic(7) == 1, n = fread(id, 1, 'uint16'); else, n = fread(id, 1, 'uint32'); end
head = char(fread(id, n, 'uint8').');
tok = regexp(head, '''descr'':\s*''([^'']*)''', 'tokens', 'once');
type = tok{1};
tok = regexp(head, '''shape'':\s*\(([^)]*)\)', 'tokens', 'once');
shape = sscanf(strrep(tok{1}, ',', ' '), '%f').';
fortran = ~isempty(regexp(head, '''fortran_order'':\s*True', 'once'));
names = {'f8', 'double'; 'f4', 'single'; 'c16', 'double'; 'c8', 'single'; 'b1', 'uint8'; ...
    'i1', 'int8'; 'i2', 'int16'; 'i4', 'int32'; 'i8', 'int64'; ...
    'u1', 'uint8'; 'u2', 'uint16'; 'u4', 'uint32'; 'u8', 'uint64'};
k = find(strcmp(names(:, 1), type(2:end)));
if isempty(k) || type(1) == '>', error('propagon:npy', 'Type %s is not supported.', type); end
a = fread(id, inf, ['*' names{k, 2}]);
if type(2) == 'c', a = complex(a(1:2:end), a(2:2:end)); end
if type(2) == 'b', a = logical(a); end
if numel(shape) < 2
    a = a(:).';                              % a vector becomes a row
elseif fortran
    a = permute(reshape(a, shape), numel(shape):-1:1);
else
    a = reshape(a, shape(end:-1:1));
end
end
