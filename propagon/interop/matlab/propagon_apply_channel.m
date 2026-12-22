function y = propagon_apply_channel(x, sampleRate, source, startTime)
%PROPAGON_APPLY_CHANNEL  Pass a waveform through a channel from Propagon.
%   Y = PROPAGON_APPLY_CHANNEL(X, SAMPLERATE, FILENAME) filters the waveform X
%   (samples by transmit antennas, as nrOFDMModulate returns it) with the path
%   gains and delays that propagon.interop.save_matlab_channel wrote. Y has one
%   column per receive antenna and 16 samples more than the longest delay at the
%   end. The first path arrives at the first sample.
%
%   PROPAGON_APPLY_CHANNEL(..., STARTTIME) starts at that time (s) of the
%   channel. Gains are interpolated linearly between snapshots and held before
%   the first and after the last one. Path loss is included in the gains.
if nargin < 4, startTime = 0; end
if isstruct(source), d = source; else, d = load(source); end
guard = 16;
[ns, np, nt, nr] = size(d.pathGains);
if size(x, 2) ~= nt
    error('propagon:antennas', 'X has %d columns, the channel has %d transmit antennas.', size(x, 2), nt);
end
tau = d.pathDelays(1, :) * sampleRate;       % changes of the delays are in the phases of the gains
len = size(x, 1) + ceil(max(tau)) + guard;
t = startTime + (0:len - 1).' / sampleRate;
y = zeros(len, nr);
for p = 1:np
    whole = floor(tau(p));
    n = (-guard:guard).' - (tau(p) - whole);
    h = sin(pi * n) ./ (pi * n);
    h(n == 0) = 1;
    h = h .* (abs(n) <= guard) .* (0.5 * (1 + cos(pi * n / (guard + 1))));
    z = conv2(x, h);                         % sample k is delayed by k - 1 - guard + whole
    s = zeros(len, nt);
    at = (1:size(z, 1)).' - guard + whole;
    ok = at >= 1 & at <= len;
    s(at(ok), :) = z(ok, :);
    for r = 1:nr
        for u = 1:nt
            g = d.pathGains(:, p, u, r);
            if ns > 1
                g = interp1(d.sampleTimes(:), g, min(max(t, d.sampleTimes(1)), d.sampleTimes(end)));
            end
            y(:, r) = y(:, r) + g .* s(:, u);
        end
    end
end
end
