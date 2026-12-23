"""An IMT-2030 (6G) technology evaluation with the published ITU-R methods.

The ITU-R published the requirements, methods and templates for 6G in
December 2026 (Reports M.2576, M.2577 and M.2578). This example describes a
radio technology, evaluates it, writes the report, and repeats a run to check
that the numbers can be reproduced. The technology is 5G NR: no 6G radio
interface is specified yet.

    python examples/90_imt2030_evaluation.py            # about 3 minutes
    python examples/90_imt2030_evaluation.py --full     # every requirement, hours, 11 GB of memory
"""
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from propagon.imt2030 import (Candidate, Evaluation, compare_channel_tables, documents, format_link_budget,  # noqa: E402
                              link_budget_table, nr_reference, plan, report)

if __name__ == "__main__":
    out = Path(tempfile.mkdtemp(prefix="imt2030_"))

    # 1. What is published, and what is still missing
    for d in documents():
        print(f"{d['document']:36s} {d['status']:10s} {d['used']}")

    # 2. The channel model of the report against Propagon's
    rows = compare_channel_tables(7.0)
    print(f"\n{len(rows)} channel model values compared, {sum(not r['same'] for r in rows)} differ:")
    for r in rows:
        if not r["same"]:
            print(f"  Table {r['table']}, {r['where']}, {r['parameter']}: ITU-R {r['itu']:g}, Propagon {r['propagon']:g}")

    # 3. Describe the technology: start from 5G NR and change it
    nr_reference().save(out / "candidate.json")
    c = Candidate.load(out / "candidate.json")
    c.name, c.dl_qm = "My study: NR with 4096QAM", 12
    c.description = "A study, not a proposal."

    # 4. Evaluate: calculated requirements first, then a few simulations
    steps = plan("full") if "--full" in sys.argv else plan("calculated") + [
        dict(function="mobility", args=dict(environment="RU-IC", speed_kmh=120.0)),
        dict(function="mobility", args=dict(environment="RU-IC", speed_kmh=500.0)),
        dict(function="connection_density", args={}),
        dict(function="positioning", args=dict(environment="InF-ISAC", users=60)),
        dict(function="sensing_factory", args=dict(drops=3, empty=3))]
    ev = Evaluation(c, evaluator="Example")
    ev.run(steps, progress=lambda i, n, s, t: print(f"[{i}/{n}] {s['function']} {s['args']} {t:.0f} s", flush=True))
    print(ev.table())

    # 5. A result from somewhere else needs evidence; what follows from it is calculated
    ev.add_external("p5_se/DU-IC/DL", 0.70, "made-up number of this example, no measurement")
    print("5th percentile user data rate:", ev.results["user_data_rate/DU-IC/DL"]["value"], "Mbit/s")

    # 6. Acceptance, report and link budget
    print(ev.acceptance())
    ev.save(out / "evaluation.json")
    report(ev, out / "evaluation.html", link_budgets=True)
    print(format_link_budget(link_budget_table("DU-IC"))[:400])

    # 7. Somebody else repeats a run from the saved file
    for r in Evaluation.load(out / "evaluation.json").verify(["peak", "connection_density"]):
        print(f"{r['requirement']:32s} {'same' if r['same'] else 'different'}")
    print("files in", out)
