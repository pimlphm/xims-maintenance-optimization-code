from __future__ import annotations

import subprocess
import sys

import predictive_loop_core as core


if __name__ == "__main__":
    completed = subprocess.run(
        ["py", "run_reproduce_current.py", "--mode", "smoke"],
        cwd=str(core.CODE_DIR),
        check=False,
    )
    sys.exit(completed.returncode)

