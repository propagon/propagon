function cross_tool_matlab(folder)
%CROSS_TOOL_MATLAB  The MATLAB 5G Toolbox part of tools/cross_tool_validation.py.
%   CROSS_TOOL_MATLAB(FOLDER) reads case.mat and the channel files that the
%   "case" step wrote to FOLDER, runs every link with functions of the 5G
%   Toolbox and writes result_matlab_1.mat, ... for the "report" step.
here = fileparts(mfilename('fullpath'));
addpath(fullfile(here, '..', 'propagon', 'interop', 'matlab'));
c = load(fullfile(folder, 'case.mat'));
release = ['R' version('-release')];
for i = 1:numel(c.links)
    started = tic;
    link = c.links{i};
    v = double(link.layers);
    names = {'QPSK', '16QAM', '64QAM'};
    carrier = nrCarrierConfig('NSizeGrid', double(c.nRB), 'SubcarrierSpacing', double(c.scs), 'NCellID', double(c.cell));
    pdsch = nrPDSCHConfig('PRBSet', 0:double(c.nRB) - 1, 'SymbolAllocation', [0 14], 'NumLayers', v, ...
        'Modulation', names{double(link.qm) / 2}, 'RNTI', double(c.rnti), 'NID', double(c.cell));
    pdsch.DMRS.DMRSPortSet = 0:v - 1;
    pdsch.DMRS.DMRSAdditionalPosition = 1;
    pdsch.DMRS.NumCDMGroupsWithoutData = 2;
    [ind, info] = nrPDSCHIndices(carrier, pdsch);
    tb = double(link.tb);
    tbs = nrTBS(pdsch.Modulation, v, double(c.nRB), info.NREPerPRB, link.rate);
    assert(tbs == size(tb, 2), 'Transport block size %d, expected %d.', tbs, size(tb, 2));

    users = max(c.user);
    H = zeros(users, 14, 12 * double(c.nRB), size(c.noise, 2), size(link.W, 2));
    gridError = 0;
    for u = 1:users
        file = fullfile(folder, sprintf('channel_%d_%d.mat', i, u));
        h = toolbox_channel(carrier, load(file));                    % subcarriers, symbols, receive, transmit
        g = propagon_channel_grid(file, double(c.scs) * 1e3, 12 * double(c.nRB), c.times);
        gridError = max(gridError, max(abs(g(:) - h(:))) / max(abs(h(:))));
        H(u, :, :, :, :) = permute(h, [2 1 3 4]);
    end
    fprintf('nrPerfectChannelEstimate against propagon_channel_grid: %.2g\n', gridError);

    enc = nrDLSCH('TargetCodeRate', link.rate);
    dec = nrDLSCHDecoder('TargetCodeRate', link.rate, 'TransportBlockLength', tbs, ...
        'LDPCDecodingAlgorithm', 'Belief propagation', 'MaximumLDPCIterationCount', double(c.iterations));
    n = size(tb, 1);
    ok = false(numel(link.snr), n);
    okun = ok;
    keep = double(c.saved);
    bits = zeros(keep, info.G);
    for b = 1:n
        setTransportBlock(enc, tb(b, :).');
        coded = enc(pdsch.Modulation, v, info.G, 0);
        grid = nrResourceGrid(carrier, v);
        grid(ind) = nrPDSCH(carrier, pdsch, coded);
        % 3 dB more power on the DM-RS with two CDM groups without data (TS 38.214 Table 4.1-1)
        grid(nrPDSCHDMRSIndices(carrier, pdsch)) = 10 ^ (3 / 20) * nrPDSCHDMRS(carrier, pdsch);
        if b <= keep
            bits(b, :) = coded;
            grids(b, :, :, :) = permute(grid, [3 1 2]); %#ok<AGROW>
            wave(b, :, :) = nrOFDMModulate(carrier, grid, 'Windowing', 0).'; %#ok<AGROW>
        end
        u = c.user(b);
        W = reshape(link.W(u, :, :), size(link.W, 2), v);
        h = permute(reshape(H(u, :, :, :, :), 14, [], size(H, 4), size(H, 5)), [2 1 3 4]);
        he = reshape(reshape(h, [], size(W, 1)) * W, size(h, 1), 14, size(h, 3), v);
        y0 = sum(he .* reshape(grid, size(grid, 1), 14, 1, v), 4);
        noise = reshape(double(c.noise(b, :, :, :)), size(c.noise, 2), size(h, 1), 14);
        noise = permute(noise, [2 3 1]);
        for s = 1:numel(link.snr)
            n0 = 10 ^ (-link.snr(s) / 10);
            [rx, hest] = nrExtractResources(ind, y0 + sqrt(n0) * noise, he);
            [eq, csi] = nrEqualizeMMSE(rx, hest, n0);
            ok(s, b) = decode(eq, csi, n0);
            % The output of nrEqualizeMMSE is mu * x + noise, demapped as if mu were 1;
            % once more with mu divided out
            mu = 1 - n0 ./ csi;
            okun(s, b) = decode(eq ./ mu, csi .* mu, n0);
        end
    end
    r = struct('version', release, 'ok', ok, 'okun', okun, 'bits', int8(bits), 'grid', grids, 'wave', wave, 'H', H, ...
        'propagon_channel_grid_error', gridError, 'seconds', toc(started));
    save(fullfile(folder, sprintf('result_matlab_%d.mat', i)), '-struct', 'r', '-v7');
    fprintf('%s link %d: BLER %s, %.0f s\n', release, i, mat2str(1 - mean(ok, 2).', 3), toc(started));
    clear grids wave
end

    function good = decode(eq, csi, n0)
        llr = nrPDSCHDecode(carrier, pdsch, eq, n0);
        csi = nrLayerDemap(csi);
        weight = repmat(csi{1}.', double(link.qm), 1);
        [out, failed] = dec(llr{1} .* weight(:), pdsch.Modulation, v, 0);
        good = ~failed && isequal(double(out(:)), tb(b, :).');
        resetSoftBuffer(dec, 0);
    end
end

function h = toolbox_channel(carrier, d)
% Channel of the toolbox itself, from path gains and band-limited path filters.
info = nrOFDMInfo(carrier);
k = [0:info.Nfft / 2 - 1, -info.Nfft / 2:-1].' / info.Nfft;
filters = ifft(exp(-2i * pi * k * (d.pathDelays(1, :) * info.SampleRate)));
% one set of gains per symbol, from its first sample on
starts = cumsum([0, info.SymbolLengths(1:13)]).' / info.SampleRate;
h = nrPerfectChannelEstimate(carrier, d.pathGains, filters, 0, starts);
end
