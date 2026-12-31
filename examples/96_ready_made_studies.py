"""Ready-made studies: a question in, an answer with its report out (propagon.studies)."""
from propagon import studies
from propagon.studies import Setting, bars, study, table

# 1. The studies that come with Propagon
for name, s in studies.catalog().items():
    print(f"{name:10s} {s.question}")

# 2. Run one as it is: where should base stations go on this map?
r = studies.run("sites")
print("\n" + r.answer)
r.save("study-sites")                       # report.html, result.json, CSV files and the setup

# 3. Change settings: the same map at 28 GHz, with small poles in the streets
r = studies.run("sites", frequency_ghz=28.0, where="poles", candidates=30, power_dbm=40.0, signal_dbm=-100.0)
print("\n" + r.answer)


# 4. A study of your own: a function with its question and settings above it
@study("reach", "How far does a street-level link reach?",
       "Compares the path loss of 3GPP TR 38.901 with the loss that a link can bear.",
       [Setting("frequency_ghz", 3.5, "Carrier frequency", "GHz", 0.5, 100),
        Setting("budget_db", 120.0, "Largest path loss the link can bear", "dB", 60, 200)], repeats=1)
def reach(p, ctx):
    import numpy as np

    from propagon.scenarios import get_scenario
    d = np.arange(20.0, 5000.0, 5.0)
    d3 = np.hypot(d, 8.5)
    out = {}
    for name, los in (("In sight", True), ("Around a corner", False)):
        pl = get_scenario("UMi").pathloss(d, d3, 10.0, np.full(d.shape, 1.5), p["frequency_ghz"], np.full(d.shape, los))[0]
        good = d[pl <= p["budget_db"]]
        out[name] = float(good.max()) if good.size else 0.0
    return dict(answer=f"About {out['In sight']:.0f} m in sight, and {out['Around a corner']:.0f} m around a corner.",
                kpis=[(k, f"{v:.0f} m") for k, v in out.items()],
                charts=[bars("Reach", "Distance (m)", list(out), [("Reach", list(out.values()))])],
                tables=[table("Reach", ["Link", "Distance (m)"], [[k, v] for k, v in out.items()])],
                assumptions=["Median path loss of UMi street canyon, without shadowing."],
                limits=["The largest distance looked at is 5 km."])


print("\n" + studies.run("reach").answer)
