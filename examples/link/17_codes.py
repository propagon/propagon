"""More channel codes (Link 3.2): convolutional, turbo, BCH with OSD, BP for any code, polar BP,
EXIT charts and weighted BP.

1. Convolutional codes: the K = 7 code with Viterbi and BCJR decoding, and the LTE tail-biting
   code;
2. the LTE turbo code (k = 1024, rate 1/3): bit error rate after 6 iterations, log-MAP against
   max-log-MAP, and LTE rate matching to 1500 bits;
3. the BCH (63, 45) code: belief propagation against ordered-statistics decoding;
4. a 5G polar code decoded by SC, CA-SCL and BP;
5. EXIT charts: the decoding threshold of a (3, 6)-regular LDPC code from its curves, and the
   turbo decoder's trajectory;
6. weighted BP (needs PyTorch): per-edge weights of the BCH (63, 45) decoder trained with
   the multi-loss, and the block error rate before and after.

    python examples/link/17_codes.py          # about two minutes on a laptop CPU
"""
import time

import numpy as np

import propagon.link as L
from propagon.link import bp, conv, exitchart, linear, turbo

# Settings and the LLRs of BPSK over AWGN
rng = np.random.default_rng(1)


def llr(c, ebno_db, rate):
    sig2 = 1.0 / (2.0 * rate * 10 ** (ebno_db / 10.0))
    return 2.0 * ((1.0 - 2.0 * c) + rng.normal(0.0, np.sqrt(sig2), c.shape)) / sig2


print("1. Convolutional codes, k = 1000, 200 blocks")
k7 = conv.conv_code(0.5, 7)                                  # (171, 133) octal
u = rng.integers(0, 2, (200, 1000))
c = conv.conv_encode(u, k7, "zero")
for eb in (2.0, 3.0, 4.0):
    y = llr(c, eb, 0.5)
    v = conv.viterbi_decode(y, k7, "zero")
    b = conv.bcjr_decode(y, k7, "zero", hard_out=True)
    print(f"   K=7 rate 1/2 at {eb} dB: BER Viterbi {np.mean(v != u):.2e}, BCJR {np.mean(b != u):.2e}")
lte = conv.lte_conv_code()
u40 = rng.integers(0, 2, (2000, 40))
y = llr(conv.conv_encode(u40, lte, "tail-biting"), 2.0, 1 / 3)
print(f"   LTE tail-biting K=7 rate 1/3, 40 bits at 2 dB: BLER "
      f"{np.mean((conv.viterbi_decode(y, lte, 'tail-biting') != u40).any(1)):.3f}")

print("2. LTE turbo code, k = 1024, rate 1/3, 6 iterations, 100 blocks")
tc = turbo.turbo_code(1024)
u = rng.integers(0, 2, (100, 1024))
c = turbo.turbo_encode(u, tc)
for eb in (0.25, 0.5, 0.75):
    y = llr(c, eb, tc.rate)
    t = time.time()
    a = turbo.turbo_decode(y, tc, 6)
    dt = time.time() - t
    m = turbo.turbo_decode(y, tc, 6, algorithm="maxlog", ext_scale=0.7)
    print(f"   {eb} dB: BER log-MAP {np.mean(a != u):.2e} ({dt:.1f} s), max-log-MAP x0.7 {np.mean(m != u):.2e}")
d = turbo.turbo_streams(c, tc)
e = turbo.turbo_rate_match(d, 1500, rv=0)                    # rate 0.68
y = turbo.turbo_codeword(turbo.turbo_rate_recover(llr(e, 3.0, 1024 / 1500), tc.k + 4, rv=0))
print(f"   rate matched to E = 1500 (rv 0) at 3 dB: BLER {np.mean((turbo.turbo_decode(y, tc, 8) != u).any(1)):.2f}")

print("3. BCH (63, 45): belief propagation against OSD, 400 blocks")
bch = linear.bch_code(6, 3)
u = rng.integers(0, 2, (400, bch.k))
c = linear.linear_encode(u, bch)
for eb in (3.0, 4.0, 5.0):
    y = llr(c, eb, bch.rate)
    r = bp.bp_decode(y, bch.H, 20)
    o1 = linear.osd_decode(y, bch, 1, return_codeword=True)
    o2 = linear.osd_decode(y, bch, 2, return_codeword=True)
    print(f"   {eb} dB: BLER BP {np.mean((r.bits != c).any(1)):.3f}, OSD-1 {np.mean((o1 != c).any(1)):.3f}, "
          f"OSD-2 {np.mean((o2 != c).any(1)):.3f}")

print("4. 5G polar code K = 100 (incl. CRC-11), E = 256: SC, CA-SCL-8 and BP, 400 blocks")
pc = L.polar_code(100, 256)
msg = rng.integers(0, 2, (400, 89))
cb = L.crc_attach(msg, "11")
f = L.polar_rate_match(L.polar_encode(cb, pc), pc)
for eb in (2.0, 3.0):
    y = L.polar_rate_recover(llr(f, eb, 89 / 256), pc)
    sc = L.polar_decode(y, pc, 1)[0][:, 0]
    cand, met = L.polar_decode(y, pc, 8)
    scl, _ = L.select_path(cand, met, L.crc_check(cand, "11"))
    bpd = L.polar_bp_decode(y, pc, 50)
    print(f"   {eb} dB: BLER SC {np.mean((sc != cb).any(1)):.3f}, CA-SCL-8 {np.mean((scl != cb).any(1)):.3f}, "
          f"BP {np.mean((bpd != cb).any(1)):.3f}")

print("5. EXIT charts")
H = linear.regular_ldpc(4002, 3, 6, seed=1)
for eb in (1.0, 1.1, 1.2):
    ia, ev, ec = exitchart.ldpc_exit_curves(H, eb, n_points=1001)
    gap = (ev - np.interp(ia, ec, ia))[1:-1].min()
    print(f"   (3,6)-regular at {eb} dB: tunnel {'open' if gap > 0 else 'closed'} (narrowest {gap:+.4f})")
print("   the analytic threshold of the (3,6) ensemble is 1.11 dB")
ia, ie = exitchart.bcjr_exit_curve(tc.rsc, 0.5, np.linspace(0, 0.99, 6), k=4000, rng=2)
print("   turbo constituent decoder at 0.5 dB, I_A -> I_E:", " ".join(f"{a:.2f}->{b:.2f}" for a, b in zip(ia, ie)))
e1, e2 = exitchart.turbo_exit_trajectory(turbo.turbo_code(6144), 0.5, 8, n_blocks=2, rng=3)
print("   trajectory (k = 6144):", " ".join(f"{x:.2f}" for x in e2))

print("6. Weighted BP on BCH (63, 45), 10 iterations")
try:
    import torch

    from propagon.link import engine as E
except ImportError:
    print("   needs PyTorch (pip install propagon[torch])")
else:
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(1)
    np.random.seed(1)
    dec = E.BPDecoder(bch.H, 10, trainable=True, per_iteration=True)
    opt = torch.optim.Adam(dec.parameters(), lr=0.01)
    zeros = torch.zeros(120, bch.n, dtype=torch.float64)
    t = time.time()
    for step in range(600):
        eb = torch.tensor(np.random.choice([1, 2, 3, 4, 5, 6], 120))[:, None]
        sig2 = 1.0 / (2.0 * bch.rate * 10 ** (eb / 10.0))
        y = 2.0 * (1.0 + torch.randn(120, bch.n, dtype=torch.float64) * sig2.sqrt()) / sig2
        loss = E.bp_multiloss(dec(y, keep_history=True).history, zeros)
        opt.zero_grad()
        loss.backward()
        opt.step()
    w = dec.weights.detach().numpy()
    print(f"   trained 600 steps in {time.time() - t:.0f} s; weights from {w.min():.2f} to {w.max():.2f}")
    u = rng.integers(0, 2, (3000, bch.k))
    c = linear.linear_encode(u, bch)
    for eb in (4.0, 5.0, 6.0):
        y = llr(c, eb, bch.rate)
        a = bp.bp_decode(y, bch.H, 10)
        b = bp.bp_decode(y, bch.H, 10, weights=w)
        print(f"   {eb} dB: BLER BP {np.mean((a.bits != c).any(1)):.4f}, weighted BP {np.mean((b.bits != c).any(1)):.4f}")
