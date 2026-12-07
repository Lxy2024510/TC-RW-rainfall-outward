"""Paths and provenance for the CP analysis and its isolated pilot."""
import hashlib
import json
import os
from pathlib import Path

CODE = Path(__file__).resolve().parent
PROJECT = CODE.parents[2]
DATA_HOME = PROJECT / "Data/Intermediate/ERA5/CP"
SOURCE = PROJECT / "Data/Raw/ERA5/PRESS_LEV_HOU/ERA5_cp_1980_2025_3h_nc"
PRODUCTION_BASE = PROJECT / "Data/Processed/IBTrACS/PRE_DATA_IBT_1982_2024_BASE.csv"
THRESHOLDS = (10, 20, 30, 40)
PRODUCTION_ROWS = 211857
PILOT = os.environ.get("ERA5_CP_PILOT", "0") == "1"
OUTPUT = DATA_HOME/"_pilot" if PILOT else DATA_HOME
BASE_CSV = OUTPUT/"PILOT_BASE.csv" if PILOT else PRODUCTION_BASE
GRID_DIR = OUTPUT/"grid"
THRESHOLD_DIR = OUTPUT/"threshold_tables"
WINDOW_DIR = OUTPUT/"windows"
LOG_DIR = OUTPUT/"logs"
GRID_MANIFEST = GRID_DIR/"source_manifest.json"
GRID_COMPLETE = LOG_DIR/"run1"/"summary.json"
WORKERS = int(os.environ.get("ERA5_CP_WORKERS", "4" if PILOT else "8"))
if not 1 <= WORKERS <= 24:
    raise ValueError("ERA5_CP_WORKERS must be between 1 and 24")


def sha256(path):
    with Path(path).open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def expected_base_rows():
    if PILOT:
        with BASE_CSV.open(encoding="utf-8") as stream:
            return sum(1 for _ in stream)-1
    return PRODUCTION_ROWS


def write_json(path, info):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    pending.write_text(json.dumps(info, indent=2)+"\n", encoding="utf-8")
    os.replace(pending, path)


def bind_cache(path, provenance):
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != provenance:
            raise RuntimeError(f"Inputs or code changed for cache {path}. Use a fresh cache directory.")
    else:
        write_json(path, provenance)


def verify_summary_inputs(script):
    manifest = json.loads(GRID_MANIFEST.read_text(encoding="utf-8"))
    completion = json.loads(GRID_COMPLETE.read_text(encoding="utf-8"))
    if (manifest["base_sha256"] != sha256(BASE_CSV)
            or completion.get("errors") != 0
            or completion.get("records") != expected_base_rows()
            or completion.get("grid_manifest_sha256") != sha256(GRID_MANIFEST)):
        raise RuntimeError("RUN1 completion log does not match the active BASE and grid manifest")
    bind_cache(OUTPUT/"summary"/"_year_cache_v3"/"source_manifest.json", {
        "grid_manifest_sha256": sha256(GRID_MANIFEST),
        "summarizer_sha256": sha256(script),
        "thresholds_mm_per_3h": list(THRESHOLDS),
    })
