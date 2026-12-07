"""Select real storms that exercise CP extraction and the window pipeline."""
import pandas as pd
import cp_config as config


def main():
    if not config.PILOT:
        raise RuntimeError("Prepare pilot with ERA5_CP_PILOT=1")
    base = pd.read_csv(config.PRODUCTION_BASE,dtype={"SID":str,"RAIN_TIME_ID":str},low_memory=False)
    time = pd.to_datetime(base.ISO_TIME)
    dates = time.dt
    masks = {
        "year_boundary": ((dates.month==12)&(dates.day==31))|((dates.month==1)&(dates.day==1)),
        "leap_day": dates.month.eq(2)&dates.day.eq(29),
        "dateline": base.USA_LON.abs().gt(178),
        "closest_coast": base.CAL_DIST_REAL.between(0,150),
        "extratropical": base.NATURE.fillna("").str.strip().eq("ET"),
        "open_ocean": base.CAL_DIST_REAL.gt(650),
    }
    tracks = {}
    for reason, mask in masks.items():
        candidates = base.loc[mask,"SID"].drop_duplicates()
        eligible = [sid for sid in candidates if sid not in tracks]
        if not eligible:
            raise RuntimeError(f"No pilot storms found for {reason}")
        for sid in sorted({eligible[0],eligible[len(eligible)//2],eligible[-1]}):
            tracks[sid] = reason
    pilot = base.loc[base.SID.isin(tracks)].copy()
    pilot["PRODUCTION_ROW_ID"] = pilot.index
    pilot["PILOT_SELECTION"] = pilot.SID.map(tracks)
    config.OUTPUT.mkdir(parents=True,exist_ok=True)
    config.write_json(config.OUTPUT/"pilot_selection.json",tracks)
    pilot.to_csv(config.BASE_CSV,index=False)
    print(f"Pilot BASE: {len(pilot)} records from {len(tracks)} whole storms.")


if __name__=="__main__":
    main()
