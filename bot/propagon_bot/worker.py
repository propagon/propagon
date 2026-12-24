"""Runs one job: ``python -m propagon_bot.worker FOLDER MEMORY_MB`` reads job.json and writes result.json."""
from __future__ import annotations

import json
import os
import sys
import traceback


def main(folder: str, memory_mb: int) -> None:
    try:                                                           # when memory runs out, Linux ends the job, not the bot
        with open("/proc/self/oom_score_adj", "w") as f:
            f.write("1000")
    except OSError:
        pass
    try:
        import resource
        # RLIMIT_DATA counts what is really allocated for data; RLIMIT_AS would also count reserved addresses.
        resource.setrlimit(resource.RLIMIT_DATA, (memory_mb << 20, memory_mb << 20))
        resource.setrlimit(resource.RLIMIT_FSIZE, (200 << 20, 200 << 20))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    except (ImportError, ValueError, OSError):
        pass
    from . import sims
    with open(os.path.join(folder, "job.json")) as f:
        job = json.load(f)
    try:
        result = sims.KINDS[job["kind"]](folder, **job["args"])
    except sims.Problem as e:
        result = dict(error=str(e))
    except MemoryError:
        result = dict(error="It needed more memory than one job may use here. Try a smaller area or fewer points.")
    except Exception as e:                                         # the log keeps the details, the person gets one line
        traceback.print_exc()
        result = dict(error=f"The simulation failed: {type(e).__name__}. If this looks like a bug, "
                            "please report it at https://github.com/propagon/propagon/issues")
    tmp = os.path.join(folder, "result.part")
    with open(tmp, "w") as f:
        json.dump(result, f, default=float)
    os.replace(tmp, os.path.join(folder, "result.json"))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
