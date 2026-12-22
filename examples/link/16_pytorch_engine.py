"""The PyTorch engine of Propagon Link (Link 3.1).

Every block of the link chain on tensors: batched, on any device PyTorch supports, and
differentiable. The example shows

1. the engine's blocks give the NumPy blocks' results (16QAM LLRs, an LDPC-coded transport
   block, a TDL-C coded link with the same random numbers);
2. the batched coded-link simulator: the same BLER curve as the NumPy simulator, then the
   same link with channels, bits and noise drawn on the device;
3. gradients through the whole chain: the normalised min-sum factor and the demapper's LLR
   scale of a 6-iteration flooding LDPC decoder trained end to end on TDL-C slots, and the
   BLER before and after.

    python examples/link/16_pytorch_engine.py            # about two minutes on a laptop CPU
    python examples/link/16_pytorch_engine.py --cuda     # on a GPU

Needs PyTorch (pip install propagon[torch]).
"""
import sys
import time

import numpy as np
import torch

import propagon.link as L
from propagon.cdl import TDL
from propagon.link import engine as E
from propagon.link.channel import channel_times

# 1. Settings: device, carrier and random generator
DEV = "cuda" if "--cuda" in sys.argv and torch.cuda.is_available() else "cpu"
CAR = L.Carrier(n_rb=24, scs_khz=30)
rng = np.random.default_rng(0)

print("1. The engine equals the NumPy blocks")
bits = rng.integers(0, 2, 4 * 600)
x = L.modulate(bits, "16qam")
y = x + 0.25 * (rng.standard_normal(x.shape) + 1j * rng.standard_normal(x.shape))
d = np.abs(E.demodulate(torch.tensor(y, device=DEV), "16qam", 0.125).cpu().numpy() - L.demodulate(y, "16qam", 0.125))
print(f"   16QAM exact LLRs: largest difference {d.max():.1e}")
A = L.transport_block_size(4, 0.5, n_re=4000)
tb = rng.integers(0, 2, (4, A))
cw = L.sch_encode(tb, 0.5, 16000, 4)
llr = (1 - 2.0 * cw) * 1.2 + rng.standard_normal(cw.shape)
a, b = L.sch_decode(llr, A, 0.5, 4), E.sch_decode(torch.tensor(llr, device=DEV), A, 0.5, 4)
blocks = f"{a.layout.C} code block" + ("s" if a.layout.C > 1 else "")
print(f"   DL-SCH ({A} bits, {blocks}): codewords equal "
      f"{np.array_equal(E.sch_encode(tb, 0.5, 16000, 4).cpu().numpy(), cw)}, "
      f"decoded bits equal {np.array_equal(a.bits, b.bits.cpu().numpy())}, "
      f"iterations equal {np.array_equal(a.iterations, b.iterations.cpu().numpy())}")


def drop(r):
    return TDL.from_3gpp("C", 300e-9).channel(n_rx=2, max_doppler=50, times=channel_times(CAR, 1), rng=r)


print("\n2. Batched coded-link simulator (MCS 16, 24 PRB, TDL-C 300 ns, 2 rx)")
snr = [4, 6, 8, 10]
t = time.time()
ref = L.run_coded(CAR, 16, "qam64", snr, n_blocks=40, channel_factory=drop, rng=1)
t_np = time.time() - t
t = time.time()
eng = E.run_coded(CAR, 16, "qam64", snr, n_blocks=40, channel_factory=drop, rng=1, device=DEV)
t_en = time.time() - t
print(f"   NumPy   BLER {np.round(ref.bler, 3)}  {t_np:.1f} s")
print(f"   engine  BLER {np.round(eng.bler, 3)}  {t_en:.1f} s  (same slots: equal = {np.array_equal(ref.bler, eng.bler)})")
fad = E.TDLChannel("C", 300e-9, 50, n_rx=2).to(DEV)
t = time.time()
dev = E.run_coded(CAR, 16, "qam64", snr, n_blocks=200, fading=fad, rng=1, device=DEV, batch=50)
print(f"   on the device, 200 slots: BLER {np.round(dev.bler, 3)}  {time.time() - t:.1f} s")

print("\n3. Training through the chain (MCS 14, 6 PRB, flooding NMS decoder, 6 iterations)")
small = L.Carrier(n_rb=6, scs_khz=30)
model = E.CodedLink(small, 14, fading=E.TDLChannel("C", 300e-9, 100, n_rx=2), max_iter=6, algorithm="nms",
                    alpha=1.0, schedule="flooding").to(DEV)


def bler(m, snrs=(6.0, 7.0, 8.0), n=4, batch=100):
    g = torch.Generator(device=DEV).manual_seed(123)
    with torch.no_grad():
        ok = torch.cat([m(batch, torch.tensor(snrs), generator=g)["tb_ok"] for _ in range(n)], dim=1)
    return 1 - ok.double().mean(1).cpu().numpy()


print(f"   before: alpha {model.alpha.item():.3f}, BLER at 6/7/8 dB {np.round(bler(model), 3)}")
opt = torch.optim.Adam([model.alpha, model.llr_scale], lr=0.02)
g = torch.Generator(device=DEV).manual_seed(0)
t = time.time()
for step in range(150):
    out = model(32, torch.tensor([6.0, 8.0]), generator=g)
    opt.zero_grad()
    out["loss"].backward()
    opt.step()
print(f"   after 150 steps ({time.time() - t:.0f} s): alpha {model.alpha.item():.3f}, "
      f"LLR scale {model.llr_scale.item():.3f}, BLER {np.round(bler(model), 3)}")
