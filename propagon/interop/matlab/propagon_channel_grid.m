function H = propagon_channel_grid(source, subcarrierSpacing, numSubcarriers, symbolTimes)
%PROPAGON_CHANNEL_GRID  Channel of every subcarrier and symbol from Propagon.
%   H = PROPAGON_CHANNEL_GRID(FILENAME, SUBCARRIERSPACING, NUMSUBCARRIERS,
%   SYMBOLTIMES) returns the frequency response of a channel written by
%   propagon.interop.save_matlab_channel as an array of subcarriers by symbols
%   by receive by transmit antennas, the size of a 5G Toolbox perfect channel
%   estimate. SUBCARRIERSPACING is in Hz, SYMBOLTIMES in seconds (the centres of
%   the symbols). Subcarrier k is at (k - 1 - NUMSUBCARRIERS/2) times the spacing.
if isstruct(source), d = source; else, d = load(source); end
if nargin < 4, symbolTimes = d.sampleTimes(1); end
[ns, np, nt, nr] = size(d.pathGains);
f = ((0:numSubcarriers - 1).' - numSubcarriers / 2) * subcarrierSpacing;
E = exp(-2i * pi * f * d.pathDelays(1, :));
t = min(max(symbolTimes(:), d.sampleTimes(1)), d.sampleTimes(end));
H = zeros(numSubcarriers, numel(t), nr, nt);
for r = 1:nr
    for u = 1:nt
        g = reshape(d.pathGains(:, :, u, r), ns, np);
        if ns > 1
            g = interp1(d.sampleTimes(:), g, t);
        else
            g = repmat(g, numel(t), 1);
        end
        H(:, :, r, u) = E * reshape(g, numel(t), np).';
    end
end
end
