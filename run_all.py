"""Generate the manuscript and reviewer-response figures, plus the Extended Data figures and table."""

import os
from pathlib import Path
import subprocess
import sys

from matplotlib.font_manager import FontProperties, findfont


SCRIPT_GROUPS = (
    ("Main manuscript", ("MAIN_FIG1", "MAIN_FIG2", "MAIN_FIG3")),
    ("Extended Data", tuple(f"EXTENDED_DATA_FIG{i}" for i in range(1, 11)) + ("EXTENDED_DATA_TABLE1",)),
    ("Point by point response", tuple(f"FIG_R{i}" for i in range(1, 17))),
)


def main():
    try:
        findfont(FontProperties(family="Arial"), fallback_to_default=False)
    except ValueError:
        print("Install Arial before running the figure and table scripts.", file=sys.stderr)
        return 1

    root = Path(__file__).resolve().parent
    scripts = [Path("Plot_code_revision") / directory / f"{stem}.py"
               for directory, stems in SCRIPT_GROUPS for stem in stems]
    log_path = Path("Results_revision") / "run.log"
    (root / log_path.parent).mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    with (root / log_path).open("wb") as log:
        for index, script in enumerate(scripts, 1):
            progress = f"[{index:02d}/{len(scripts)}] {script.as_posix()}"
            print(progress, flush=True)
            log.write(f"\n{progress}\n".encode("utf-8"))
            log.flush()
            completed = subprocess.run([sys.executable, "-B", str(script)], cwd=root, env=env,
                                       stdout=log, stderr=subprocess.PIPE)
            if completed.stderr:
                log.write(completed.stderr)
                print(completed.stderr.decode("utf-8", errors="replace"), end="", file=sys.stderr)
            if completed.returncode:
                print(f"Failed to complete {script.name}. See {log_path.as_posix()}.", file=sys.stderr)
                return completed.returncode

    print(f"Completed {len(scripts)} scripts. Run log: {log_path.as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
