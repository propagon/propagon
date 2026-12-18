# Propagon Link

A link-level simulator for NR and 6G on Propagon channels. Powered by JuliaSpace LLC.

```python
import numpy as np
import propagon as pg
from propagon import link as L

c = L.Carrier(bandwidth_mhz=100, scs_khz=30)        # 273 RB, nfft 4096, 122.88 MHz
bits = L.random_bits(c.n_sc * 14 * 8, rng=1)
grid = L.modulate(bits, "256qam").reshape(1, c.n_sc, 14, order="F")   # (ports, subcarriers, symbols)
x = L.ofdm_modulate(grid, c, window=64)             # TS 38.211 5.3.1 + WOLA

ch = pg.cdl.TDL.from_3gpp("C", delay_spread=100e-9).channel(
    fc=3.5e9, speed=30, times=L.channel_times(c, 1, per_sample=2), rng=2)
y = L.apply_channel_time(x, ch, c.sample_rate, n0=L.snr_to_n0(30))
Y = L.ofdm_demodulate(y, c, 1)
H = L.frequency_channel(ch, c, 1)                   # perfect CSI per resource element
x_hat, var = L.equalize(Y, H, L.snr_to_n0(30), "mmse")
llr = L.demodulate(x_hat[0].ravel(order="F"), "256qam", var[0].ravel(order="F"))
print(L.ber(bits, llr < 0), L.ber_rayleigh("256qam", 30))

r = L.run_uncoded(c, "64qam", [10, 15, 20, 25])     # the same chain in one call
```

## Conventions
- Grids are `(ports, subcarriers, symbols)`; subcarrier k sits at `(k - N_sc/2) * scs`.
- FFTs are unitary: unit-energy resource elements and noise `n0` per time sample give
  Es/N0 = 1/n0 per resource element, whatever the oversampling.
- LLR = ln P(b=0)/P(b=1): positive means 0.
- A channel is any `propagon.Channel`. Take its snapshots at `channel_times(carrier, n_slots)`
  (one per symbol) or with `per_sample=k` for fast fading in the time domain.

## Sources
- 3GPP TS 38.211 V19.5.0 Clauses 4.2-4.4 (numerologies, frame structure), 5.1 (modulation
  mapper), 5.3.1 (OFDM baseband signal).
- 3GPP TS 38.104 V20.1.0 Tables 5.3.2-1..3 (transmission bandwidth configuration).

See [link-changelog.md](link-changelog.md) for what each Link release added.
