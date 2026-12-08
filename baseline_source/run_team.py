"""One command to reproduce both team members' experiments and contributions."""

import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
a = p.parse_args()
for script, extra in [("run_experiments.py", ["--with-text"]), ("run_rf.py", [])]:
    subprocess.run(
        [
            sys.executable,
            str(ROOT / script),
            "--output-dir",
            str(a.output_dir.resolve()),
            *extra,
        ],
        check=True,
    )
