function channel = propagon_nr_channel(source, type)
%PROPAGON_NR_CHANNEL  5G Toolbox channel with a delay profile from Propagon.
%   CHANNEL = PROPAGON_NR_CHANNEL(FILENAME, "CDL") creates an nrCDLChannel,
%   PROPAGON_NR_CHANNEL(FILENAME, "TDL") an nrTDLChannel, with the custom delay
%   profile that propagon.interop.save_matlab_channel wrote to FILENAME.
%   FILENAME can also be the struct itself. Set SampleRate, the antenna arrays
%   and the seed as usual afterwards.
if nargin < 2, type = 'CDL'; end
type = lower(char(type));
if isstruct(source), p = source; else, p = load(source); end
if isfield(p, type), p = p.(type); end
if ~isfield(p, 'PathDelays')
    error('propagon:profile', 'No %s profile: pass %s=... to save_matlab_channel.', upper(type), type);
end
if strcmp(type, 'cdl'), channel = nrCDLChannel; else, channel = nrTDLChannel; end
channel.DelayProfile = 'Custom';
names = fieldnames(p);
los = false;                                 % switches first: they enable other properties
if isfield(p, 'HasLOSCluster')
    los = logical(p.HasLOSCluster);
    channel.HasLOSCluster = los;
end
if isfield(p, 'FadingDistribution')
    channel.FadingDistribution = char(p.FadingDistribution);
    los = strcmp(channel.FadingDistribution, 'Rician');
end
for k = 1:numel(names)
    if any(strcmp(names{k}, {'DelayProfile', 'HasLOSCluster', 'FadingDistribution'})), continue; end
    if strncmp(names{k}, 'KFactor', 7) && ~los, continue; end
    channel.(names{k}) = p.(names{k});
end
end
