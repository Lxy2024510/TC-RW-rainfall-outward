"""Extract the threshold-free CP mean for the frozen first-RW cohort."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr

PROJECT = Path(__file__).resolve().parents[2]
SOURCE = PROJECT / "Data/Processed/Revision/First_RW_384/ERA5_CP"
COHORT = SOURCE/"COHORT_384_CP_TIME_KEYS.csv"
GRID = PROJECT / "Data/Intermediate/ERA5/CP/grid"
NETCDF = PROJECT / "Data/Raw/ERA5/PRESS_LEV_HOU/ERA5_cp_1980_2025_3h_nc"
BASE = PROJECT / "Data/Processed/IBTrACS/PRE_DATA_IBT_1982_2024_BASE.csv"
HOURS = list(range(0,25,3))
VARIABLE = "CP_AWMEAN_200_500_MM_3H"


def read_grid(task):
    row_id, tag = task
    path = GRID/tag[:4]/f"row_{row_id:09d}_{tag}.csv.gz"
    data = pd.read_csv(path,usecols=["PRECIP_3H","DIST_KM","AREA_KM2","RAIN_VOLUME_M3"])
    assert np.isfinite(data.to_numpy()).all(), path
    assert data.AREA_KM2.gt(0).all() and data.PRECIP_3H.ge(0).all(), path
    assert data.DIST_KM.between(0,500.01).all(), path
    ring = data.loc[data.DIST_KM.gt(200)&data.DIST_KM.le(500)]
    assert len(ring)>0, path
    area = ring.AREA_KM2.to_numpy()
    cp = ring.PRECIP_3H.to_numpy()
    weight_mean = np.average(cp,weights=area)
    np.testing.assert_allclose(weight_mean,ring.RAIN_VOLUME_M3.sum()/(1000*area.sum()),rtol=6e-8,atol=1e-10)
    return {"ROW_ID":row_id,VARIABLE:weight_mean,"RING_AREA_KM2":area.sum(),
            "GRID_COUNT":len(ring),"ZERO_CP_GRID_COUNT":int((cp==0).sum())}


def check_netcdf(control):
    path = NETCDF/f"cp_3h_{control.ISO_TIME:%Y%m}.nc"
    with xr.open_dataset(path) as ds:
        snapshot = ds.sel(time=control.ISO_TIME)
        assert snapshot.source_hour_count.item()==3
        stamps=pd.to_datetime(snapshot.time_bnds.values)
        assert stamps[0]==control.ISO_TIME and stamps[1]==stamps[0]+pd.Timedelta(hours=3)
        lat=np.deg2rad(snapshot.lat.values)
        tc_lat=np.deg2rad(control.USA_LAT)
        dlon=np.deg2rad(snapshot.lon.values-control.USA_LON)
        term=np.sin((lat[:,None]-tc_lat)/2)**2+np.cos(lat[:,None])*np.cos(tc_lat)*np.sin(dlon[None,:]/2)**2
        distance=6371*2*np.arcsin(np.sqrt(np.clip(term,0,1)))
        y,x=np.where((distance>200)&(distance<=500))
        dy=np.deg2rad(.125)
        a=(np.sin(np.minimum(np.pi/2,lat[y]+dy))-np.sin(np.maximum(-np.pi/2,lat[y]-dy)))*6371**2*(2*dy)
        p=snapshot.precipitation.values[y,x]
        assert len(a)==control.GRID_COUNT and np.count_nonzero(p==0)==control.ZERO_CP_GRID_COUNT
        np.testing.assert_allclose(a.sum(),control.RING_AREA_KM2,rtol=6e-8)
        value=np.average(p,weights=a)
        np.testing.assert_allclose(value,getattr(control,VARIABLE),rtol=6e-8,atol=1e-9)
        return abs(value-getattr(control,VARIABLE))


def main():
    track = pd.read_csv(COHORT,dtype={"RAIN_TIME_ID":str},parse_dates=["ISO_TIME","T0"])
    assert len(track)==3456 and track.SID.nunique()==track.EVENT_ID.nunique()==384
    assert np.isfinite(track.ROW_ID).all() and track.ROW_ID.mod(1).eq(0).all()
    track["ROW_ID"]=track.ROW_ID.astype("int64")
    assert track.ROW_ID.is_unique and not track.duplicated(["SID","RELATIVE_HOUR"]).any()
    assert track.groupby("SID").RELATIVE_HOUR.apply(lambda h:sorted(h)==HOURS).all()
    assert track.ISO_TIME.eq(track.T0+pd.to_timedelta(track.RELATIVE_HOUR,unit="h")).all()
    tags=track.ISO_TIME.dt.strftime("%Y%j.%H")
    # Earlier CSV exports dropped the last digit of midnight RAIN_TIME_IDs.
    midnight_short=tags.str.endswith(".00")&tags.str[:-1].eq(track.RAIN_TIME_ID)
    assert (tags.eq(track.RAIN_TIME_ID)|midnight_short).all()
    track["RAIN_TIME_ID"]=tags
    keys=["SID","ISO_TIME","RAIN_TIME_ID","USA_LAT","USA_LON"]
    base=pd.read_csv(BASE,usecols=keys,dtype={"RAIN_TIME_ID":str},parse_dates=["ISO_TIME"])
    expected=base.iloc[track.ROW_ID.to_numpy()].reset_index(drop=True)
    pd.testing.assert_frame_equal(track[keys],expected,check_exact=False,rtol=0,atol=1e-8)
    print(f"Processing {len(track)} validated ERA5 CP grids",flush=True)
    grids=list(track[["ROW_ID","RAIN_TIME_ID"]].itertuples(index=False,name=None))
    with ProcessPoolExecutor(max_workers=8) as pool:
        values=pd.DataFrame(pool.map(read_grid,grids,chunksize=24))
    data=track.merge(values,on="ROW_ID",validate="one_to_one").sort_values(["SID","RELATIVE_HOUR"]).reset_index(drop=True)
    assert len(data)==len(track) and np.isfinite(data[VARIABLE]).all()
    data["CP_INTERVAL_START_UTC"]=data.ISO_TIME
    data["CP_INTERVAL_END_UTC"]=data.ISO_TIME+pd.Timedelta(hours=3)
    data["FULLY_WITHIN_RW_0_24H"]=data.RELATIVE_HOUR.lt(24)
    chronological=data.sort_values("ISO_TIME")
    indices=set(chronological.iloc[np.linspace(0,len(data)-1,12,dtype=int)].index)
    for m in (data.ISO_TIME.dt.is_month_end&data.ISO_TIME.dt.hour.eq(21),data.USA_LON.abs().gt(179)):
        if m.any():
            indices.add(data.index[m][0])
    errors=[check_netcdf(row) for row in data.loc[sorted(indices)].itertuples(index=False)]
    data.to_csv(SOURCE/"MATCHED_384_TC_OUTER_CP_RECORDS.csv",index=False)
    report={"source_netcdf":str(NETCDF),"grid_root":str(GRID),"cohort":str(COHORT.name),
            "cohort_sha256":hashlib.sha256(COHORT.read_bytes()).hexdigest(),"storms":384,"snapshots":len(data),
            "verified_native_netcdf_samples":len(errors),"maximum_netcdf_control_error_mm_3h":max(errors),
            "radial_zone_km":"(200,500]","precipitation_threshold":None,
            "estimator":"Sum of CP times grid-cell area divided by area of all ring cells, including zero CP cells",
            "normalized_midnight_ids":int(midnight_short.sum()),
            "zero_cp_ring_records":int(data[VARIABLE].eq(0).sum()),"missing":0}
    (SOURCE/"CP_EXTRACTION_AUDIT.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__":
    main()
