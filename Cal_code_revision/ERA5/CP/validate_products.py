"""Recalculate control grids and validate the full RUN1–RUN4 data chain."""
from types import SimpleNamespace
import numpy as np
import pandas as pd
import xarray as xr

import cp_config as config
from RUN1_EXTRACT_CP_500KM import grid_path,read_base
from cp_geometry import calculate_grid_area_km2,extract_tc_grid
from RUN3_BUILD_CP_WINDOWS import WINDOW_THRESHOLDS,output_paths
from RUN4_CP_AREA_BOOTSTRAP import build_output_path

ZONES = ["0_100","100_200","200_300","300_400","400_500","0_200","200_500","0_500"]
EXPECTED_WINDOWS = {12:194572,24:177837,36:161648}
KEYS = ["SID","ROW_ID_S","ROW_ID_E"]


def independent_cells(ds, row):
    latitude,longitude=ds.lat.values,ds.lon.values
    north=np.deg2rad(latitude)
    center=np.deg2rad(row.USA_LAT)
    east=np.deg2rad(longitude-row.USA_LON)
    angular=np.sin((north[:,None]-center)/2)**2+np.cos(north[:,None])*np.cos(center)*np.sin(east[None,:]/2)**2
    radius=6371*2*np.arcsin(np.sqrt(np.clip(angular,0,1)))
    y,x=np.where(radius<=500)
    snapshot=ds.precipitation.sel(time=row.ISO_TIME).values
    band=(np.sin(np.deg2rad(np.minimum(90,latitude[y]+.125)))
          -np.sin(np.deg2rad(np.maximum(-90,latitude[y]-.125))))
    return pd.DataFrame({"LAT":latitude[y],"LON":longitude[x],"precip":snapshot[y,x],
                         "distance":radius[y,x],"area":6371**2*np.deg2rad(.25)*band})


def check_control_grids(base, summaries):
    selection=set(base.iloc[np.linspace(0,len(base)-1,12,dtype=int)].ROW_ID)
    time=base.ISO_TIME.dt
    extremes=[base.USA_LON.abs().lt(1),base.USA_LON.abs().gt(179),
              time.is_month_end & time.hour.eq(21), time.month.eq(12)&time.day.eq(31)&time.hour.eq(21)]
    for flag in extremes:
        if flag.any():
            selection.add(int(base.loc[flag,"ROW_ID"].iloc[0]))
    saw_zero_threshold=False
    for row in base.loc[base.ROW_ID.isin(selection)].itertuples(index=False):
        month=row.ISO_TIME.strftime("%Y%m")
        target=grid_path((row.ROW_ID,None,None,row.RAIN_TIME_ID))
        grid=pd.read_csv(target)
        with xr.open_dataset(config.SOURCE/f"cp_3h_{month}.nc") as ds:
            manual=independent_cells(ds,row)
        cells=grid.merge(manual,on=["LAT","LON"],how="outer",validate="one_to_one",indicator=True)
        assert cells._merge.eq("both").all(), (row.ROW_ID,"circle cell membership")
        np.testing.assert_allclose(cells.PRECIP_3H,cells.precip,rtol=1e-8,atol=1e-10)
        np.testing.assert_allclose(cells.AREA_KM2,cells.area,rtol=6e-8)
        np.testing.assert_allclose(cells.DIST_KM,cells.distance,rtol=6e-8,atol=1e-6)
        np.testing.assert_allclose(cells.RAIN_VOLUME_M3,cells.precip*cells.area*1000,rtol=1e-7,atol=1e-10)
        for threshold,table in summaries.items():
            selected=cells.loc[cells.precip.ge(threshold)]
            result=table.loc[row.ROW_ID]
            assert result[f"RAIN_POINT_{threshold}"]==len(selected)
            for zone in ZONES:
                lower,upper=map(int,zone.split("_"))
                kept=selected.loc[selected.distance.le(upper)&(selected.distance.gt(lower)|(lower==0))]
                volume=(kept.precip*kept.area*1000).sum()
                np.testing.assert_allclose(result[f"CP_AREA_{threshold}_{zone}"],kept.area.sum(),rtol=1e-7)
                np.testing.assert_allclose(result[f"CP_VOLUME_{threshold}_{zone}"],volume,rtol=1e-7)
            if selected.empty:
                saw_zero_threshold=True
                assert pd.isna(result[f"CP_DIST_{threshold}"])
            else:
                weights=selected.precip*selected.area
                np.testing.assert_allclose(result[f"CP_DIST_{threshold}"],np.average(selected.distance,weights=weights),rtol=1e-7)
    assert saw_zero_threshold, "Control selection must include a legitimate zero-threshold result"
    return len(selection)


def check_longitude_seam():
    row=SimpleNamespace(ISO_TIME=pd.Timestamp("2000-01-01"),USA_LAT=12.0,USA_LON=-.1)
    with xr.open_dataset(config.SOURCE/"cp_3h_200001.nc") as ds:
        manual=independent_cells(ds,row)
        lat,lon=ds.lat.values,ds.lon.values
        actual=extract_tc_grid(ds.precipitation.sel(time=row.ISO_TIME),lat,lon,
                               calculate_grid_area_km2(lat,.25,.25),.25,.25,row.USA_LAT,row.USA_LON)
    aligned=actual.merge(manual,on=["LAT","LON"],how="outer",indicator=True,validate="one_to_one")
    assert aligned._merge.eq("both").all()
    assert aligned.LON.lt(5).any() and aligned.LON.gt(355).any()
    np.testing.assert_array_equal(aligned.PRECIP_3H,aligned.precip)


def main():
    base=read_base()
    output={}
    previous=None
    tables={}
    for threshold in config.THRESHOLDS:
        path=config.THRESHOLD_DIR/f"PRE_DATA_IBT_1982_2024_CP_THRESHOLD_{threshold}.csv"
        count=f"RAIN_POINT_{threshold}"
        distance=f"CP_DIST_{threshold}"
        area=[f"CP_AREA_{threshold}_{z}" for z in ZONES]
        volume=[f"CP_VOLUME_{threshold}_{z}" for z in ZONES]
        table=pd.read_csv(path,usecols=["ROW_ID","SID","ISO_TIME","RAIN_TIME_ID","RAIN_POINT",count,distance]+area+volume,
                          dtype={"RAIN_TIME_ID":str,"SID":str},parse_dates=["ISO_TIME"]).set_index("ROW_ID")
        np.testing.assert_array_equal(table.index,base.ROW_ID)
        assert table[["SID","ISO_TIME","RAIN_TIME_ID"]].reset_index(drop=True).equals(base[["SID","ISO_TIME","RAIN_TIME_ID"]])
        assert table[count].between(0,table.RAIN_POINT).all()
        assert table[count].eq(0).equals(table[distance].isna())
        assert np.isfinite(table[area+volume]).all().all()
        assert (table[area+volume]>=0).all().all()
        assert table.loc[table[count].eq(0),area+volume].eq(0).all().all()
        for columns in (area,volume):
            np.testing.assert_allclose(table[columns[7]],table[columns[5]]+table[columns[6]],rtol=1e-10)
            np.testing.assert_allclose(table[columns[5]],table[columns[0]]+table[columns[1]],rtol=1e-10)
            np.testing.assert_allclose(table[columns[6]],table[columns[2:5]].sum(axis=1),rtol=1e-10)
        if previous is not None:
            assert (table[count]<=previous).all()
        previous=table[count]
        output[f"th{threshold}_no_exceedance"]=int(table[count].eq(0).sum())
        tables[threshold]=table
    output["independently_recalculated_grids"]=check_control_grids(base,tables)
    check_longitude_seam()
    output["longitude_seam_control"]="passed"

    for hours, thresholds in WINDOW_THRESHOLDS.items():
        wanted=base[["SID","ISO_TIME"]].assign(ISO_TIME=lambda x:x.ISO_TIME+pd.Timedelta(hours=hours))
        expected=len(base.merge(wanted,on=["SID","ISO_TIME"],validate="one_to_one"))
        if not config.PILOT:
            assert expected==EXPECTED_WINDOWS[hours]
        for threshold in thresholds:
            all_path,clean_path=output_paths(hours,threshold)
            start,end=f"CP_DIST_{threshold}_S",f"CP_DIST_{threshold}_E"
            all_rows=pd.read_csv(all_path,usecols=KEYS+[start,end])
            cleaned=pd.read_csv(clean_path,usecols=KEYS)
            assert len(all_rows)==expected and not all_rows.duplicated(KEYS).any()
            assert all_rows.loc[all_rows[[start,end]].notna().all(axis=1),KEYS].reset_index(drop=True).equals(cleaned)
            output[f"windows_{hours}h_th{threshold}"]={"all":expected,"cleaned":len(cleaned)}
    for threshold in config.THRESHOLDS:
        for group in ("OPEN_OCEAN","NEARSHORE"):
            result=pd.read_csv(build_output_path(threshold,group,"AREA"))
            assert len(result)==49 and result.UNIQUE_SID_COUNT.le(result.COMMON_VALID_WINDOW_COUNT).all()
    output.update({"base_records":len(base),"status":"PASSED"})
    path=config.LOG_DIR/"validation.json"
    config.write_json(path,output)
    print(f"End-to-end CP validation passed: {path}",flush=True)


if __name__=="__main__":
    main()
