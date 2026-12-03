"""Run the four CP stages in order, with isolated pilot and resumable products."""
import argparse
from datetime import datetime, timezone
import fcntl
from pathlib import Path
import os
import subprocess
import sys

CODE = Path(__file__).resolve().parent
STAGES = (
    "RUN1_EXTRACT_CP_500KM.py",
    "RUN2_SUMMARIZE_CP_THRESHOLDS.py",
    "RUN3_BUILD_CP_WINDOWS.py",
    "RUN4_CP_AREA_BOOTSTRAP.py",
    "validate_products.py",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    os.environ["ERA5_CP_PILOT"] = str(int(args.pilot))
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    import cp_config as config

    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    with (config.LOG_DIR/"pipeline.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"CP pipeline is already running in {config.OUTPUT}")
        status_path=config.LOG_DIR/"pipeline_state.json"
        state={"mode":"pilot" if args.pilot else "production","pid":os.getpid(),
               "started_utc":datetime.now(timezone.utc).isoformat(),"status":"running",
               "workers":config.WORKERS,"data_root":str(config.OUTPUT),"completed_stages":[]}
        stages=STAGES
        if args.pilot and not config.BASE_CSV.exists():
            stages=("prepare_pilot.py",)+stages
        try:
            for stage in stages:
                state["current_stage"]=stage
                config.write_json(status_path,state)
                print(f"Starting {stage}",flush=True)
                with (config.LOG_DIR/(stage.removesuffix(".py")+".log")).open("w",encoding="utf-8") as log:
                    subprocess.run([sys.executable,"-u",str(CODE/stage)],cwd=CODE,stdout=log,
                                   stderr=subprocess.STDOUT,check=True)
                state["completed_stages"].append(stage)
            state.update({"status":"completed","current_stage":None})
        except BaseException as error:
            state.update({"status":"failed","error":repr(error)})
            raise
        finally:
            state["ended_utc"]=datetime.now(timezone.utc).isoformat()
            config.write_json(status_path,state)


if __name__=="__main__":
    main()
