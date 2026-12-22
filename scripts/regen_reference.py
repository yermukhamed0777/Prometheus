"""Rebuild docs/reference.json from a baseline run, recording provenance."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True).strip()


def main(run: Path, out: Path) -> None:
    reference = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    reference["_provenance"] = {
        "commit": git("rev-parse", "HEAD"),
        "command": f"prometheus-gap run --out {run.as_posix()}",
        "worktree_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        "python": reference["environment"]["python"],
        "scikit-learn": reference["environment"]["scikit-learn"],
        "pymatgen": reference["environment"]["pymatgen"],
        "dataset_sha256": reference["csv_sha256"],
        "timestamp_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
    }
    out.write_text(json.dumps(reference, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(reference["_provenance"], indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
