"""Model hub (v3.0): every trained model in Propagon, with a model card.

Lists the models, prints one card, loads a model, reruns its check to confirm
the card's value on this machine, and packs your own model with its card.
"""
import tempfile
import warnings
from pathlib import Path

from propagon.ai import hub

warnings.simplefilter("ignore")

# 1. Every trained model, with its headline result
print(hub.table())

# 2. One model card: training data, valid range, accuracy and limits
card = hub.card("neural-radio-map")
print(card.markdown())

# 3. Load a model (its weight file must match the SHA-256 on the card)
rx = hub.load("neural-receiver-16qam")
print("loaded", type(rx).__name__, "for", rx.scheme)

# 4. Rerun the card's check: the same value on any machine
for mid in ("neural-receiver-16qam", "csi-compressor-80", "channel-link-diffusion"):
    r = hub.verify(mid)
    print(f"  {mid:24s} hash {'ok' if r['hash_ok'] else 'BAD'}  check {r['value']:.4f} "
          f"(card {r['expected']:.4f})  {'ok' if r['ok'] else 'DIFFERENT'}  {r['seconds']:.1f} s")

# 5. Pack your own model with its card, then add the folder to the hub
pred = hub.load("csi-predictor")
mine = hub.ModelCard.from_dict(dict(hub.card("csi-predictor").to_dict(), id="my-csi-predictor",
                                    name="My CSI predictor", summary="A copy, to show the file format."))
folder = Path(tempfile.mkdtemp())
hub.save_model(folder / "my-csi-predictor.json", mine, pred.to_dict())
print("registered:", hub.register(folder))
print("now", len(hub.models()), "models in the hub")
