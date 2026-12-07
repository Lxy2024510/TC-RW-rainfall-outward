"""Read monthly ERA5 CP and save storm-centered 500 km grid files."""
import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import gzip
from multiprocessing import Pool
from pathlib import Path
import time

import numpy as np
import pandas as pd
import xarray as xr

import cp_config as config
from cp_geometry import calculate_grid_area_km2, extract_tc_grid

FIELDS = ["LAT","LON","PRECIP_3H","DIST_KM","AREA_KM2","RAIN_VOLUME_M3"]
LOG = config.LOG_DIR/"run1"


def read_base():
    base = pd.read_csv(config.BASE_CSV, usecols=["SID","ISO_TIME","RAIN_TIME_ID","USA_LAT","USA_LON"],
                       dtype={"SID":str,"RAIN_TIME_ID":str}, parse_dates=["ISO_TIME"])
    if len(base) != config.expected_base_rows():
        raise ValueError(f"Unexpected BASE count: {len(base)}")
    time = base.ISO_TIME
    if (time.isna().any() or not time.eq(time.dt.floor("3h")).all()
            or not time.dt.strftime("%Y%j.%H").eq(base.RAIN_TIME_ID).all()
            or base.SID.isna().any() or base.duplicated(["SID","ISO_TIME"]).any()):
        raise ValueError("BASE has invalid/duplicate SID and CP time keys")
    if not np.isfinite(base[["USA_LAT","USA_LON"]]).all().all() or not base.USA_LAT.between(-90,90).all():
        raise ValueError("Invalid storm center in BASE")
    base.insert(0,"ROW_ID",np.arange(len(base),dtype=np.int64))
    return base


def grid_path(row):
    row_id, tag = row[0],row[3]
    return config.GRID_DIR/tag[:4]/f"row_{row_id:09d}_{tag}.csv.gz"


def existing_grid(path):
    try:
        with gzip.open(path,"rt",encoding="utf-8") as stream:
            return stream.readline().strip().split(",") == FIELDS and bool(stream.readline().strip())
    except (OSError, EOFError, UnicodeError):
        return False


def write_grid(path, frame):
    path.parent.mkdir(parents=True,exist_ok=True)
    staged = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with gzip.open(staged,"wt",compresslevel=1,encoding="utf-8",newline="") as stream:
            frame.to_csv(stream,index=False,columns=FIELDS,float_format="%.10g")
        os.replace(staged,path)
    finally:
        if staged.exists():
            staged.unlink()


def check_month(ds, month):
    start = pd.Timestamp(f"{month[:4]}-{month[4:]}-01")
    stop = start+pd.offsets.MonthBegin()
    expected = pd.date_range(start,stop,freq="3h",inclusive="left").to_numpy(dtype="datetime64[ns]")
    np.testing.assert_array_equal(ds.time.values,expected)
    np.testing.assert_array_equal(ds.time_bnds.values,np.column_stack([expected,expected+np.timedelta64(3,"h")]))
    precipitation = ds.precipitation
    if precipitation.dims != ("time","lat","lon") or precipitation.attrs.get("units") != "mm/3h":
        raise ValueError("Unexpected CP dimensions or units")
    np.testing.assert_array_equal(ds.lat.values,np.arange(90,-90.125,-.25))
    np.testing.assert_array_equal(ds.lon.values,np.arange(0,360,.25))
    return expected


def process_month(task):
    month,rows=task
    source = config.SOURCE/f"cp_3h_{month}.nc"
    started = time.monotonic()
    errors=[]
    pending = [row for row in rows if not existing_grid(grid_path(row))]
    report={"month":month,"records":len(rows),"existing":len(rows)-len(pending),"written":0,"grid_cells":0}
    if pending:
        try:
            with xr.open_dataset(source,cache=False) as ds:
                times=check_month(ds,month)
                indexes={pd.Timestamp(t):i for i,t in enumerate(times)}
                counts=ds.source_hour_count.values
                lat,lon=ds.lat.values,ds.lon.values
                areas=calculate_grid_area_km2(lat,.25,.25)
                for row in pending:
                    row_id,sid,stamp,tag,center_lat,center_lon=row
                    try:
                        index=indexes[stamp]
                        if counts[index] != 3:
                            raise ValueError(f"Incomplete CP source interval ({counts[index]} hours)")
                        grid=extract_tc_grid(ds.precipitation.isel(time=index),lat,lon,areas,.25,.25,center_lat,center_lon)
                        precip=grid.PRECIP_3H.to_numpy()
                        if not np.isfinite(precip).all():
                            raise ValueError(f"Missing CP cells: {int((~np.isfinite(precip)).sum())}")
                        if (precip<0).any():
                            raise ValueError(f"Negative CP cells: {int((precip<0).sum())}; minimum={precip.min():g}")
                        write_grid(grid_path(row),grid)
                        report["written"]+=1
                        report["grid_cells"]+=len(grid)
                    except (ValueError,KeyError,OSError,RuntimeError,AssertionError) as err:
                        errors.append({"month":month,"ROW_ID":row_id,"SID":sid,"ISO_TIME":str(stamp),"error":repr(err)})
        except (ValueError,KeyError,OSError,RuntimeError,AssertionError) as err:
            errors.append({"month":month,"ROW_ID":None,"SID":None,"ISO_TIME":None,"error":repr(err)})
    report["errors"]=len(errors)
    report["seconds"]=round(time.monotonic()-started,2)
    return report,errors


def main():
    base=read_base()
    columns=["ROW_ID","SID","ISO_TIME","RAIN_TIME_ID","USA_LAT","USA_LON"]
    tasks=[(month,list(part[columns].itertuples(index=False,name=None)))
           for month,part in base.groupby(base.ISO_TIME.dt.strftime("%Y%m"))]
    sources=[]
    for month,_ in tasks:
        source=config.SOURCE/f"cp_3h_{month}.nc"
        stat=source.stat()
        sources.append({"path":str(source),"size":stat.st_size,"mtime_ns":stat.st_mtime_ns})
    config.bind_cache(config.GRID_MANIFEST,{
        "base":str(config.BASE_CSV),"base_sha256":config.sha256(config.BASE_CSV),
        "extractor_sha256":config.sha256(__file__),"geometry_sha256":config.sha256(config.CODE/"cp_geometry.py"),
        "source_files":sources,
    })
    print(f"CP RUN1: {len(base):,} rows, {len(tasks)} months, {config.WORKERS} workers, {config.GRID_DIR}",flush=True)
    reports,errors=[],[]
    with Pool(config.WORKERS) as pool:
        for report,month_errors in pool.imap_unordered(process_month,tasks,chunksize=1):
            reports.append(report)
            errors.extend(month_errors)
            print(report,flush=True)
    LOG.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(reports).sort_values("month").to_csv(LOG/"months.csv",index=False)
    pd.DataFrame(errors,columns=["month","ROW_ID","SID","ISO_TIME","error"]).to_csv(LOG/"errors.csv",index=False)
    written=sum(r["written"] for r in reports)
    skipped=sum(r["existing"] for r in reports)
    summary={"records":len(base),"months":len(tasks),"written":written,"existing":skipped,"errors":len(errors),
             "grid_manifest_sha256":config.sha256(config.GRID_MANIFEST)}
    config.write_json(config.GRID_COMPLETE,summary)
    print(summary,flush=True)
    if errors or written+skipped != len(base):
        raise RuntimeError(f"RUN1 grid extraction incomplete. See {LOG/'errors.csv'}")


if __name__=="__main__":
    main()
