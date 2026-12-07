# Calculation code

Run the commands below from the package root using the `xin` environment. The calculation scripts use the package directory to resolve their inputs and outputs, so the folder can be moved or renamed. Paths in this guide are relative to the package root.

```sh
python -m pip install -r requirements-calculation.txt
```

## Recompute tables from the supplied records

The following commands write to a separate directory for comparison with the submitted figure inputs. They use the numeric records included with the package.

```sh
python Cal_code_revision/MSWEP/rebuild_main_fig1_inputs.py --output-dir Results_revision/Calculation/Main_fig1
python Cal_code_revision/Sensitivity/rebuild_samples.py --output-dir Results_revision/Calculation/Sensitivity
python Cal_code_revision/Rainfall_area/rebuild_statistics.py --output-dir Results_revision/Calculation/Rainfall_area
python Cal_code_revision/First_RW/rebuild_composites.py --output-dir Results_revision/Calculation/First_RW_384
python Cal_code_revision/EXPOSURE/compare_global_exposure.py
python Cal_code_revision/EXPOSURE/compare_non_overlapping_exposure.py
python Cal_code_revision/Mass_flux_700/build_windows_bootstrap.py --windows Data/Processed/Revision/Mass_flux/700PB/windows/NON_ET_REGIONAL_RW_STEADY_RI_WINDOWS.csv --output-dir Results_revision/Calculation/Mass_flux_700_R200_R500
python Cal_code_revision/Mass_flux_700/summarize_r300_r500.py --output-dir Results_revision/Calculation/Mass_flux_700_R300_R500
python Cal_code_revision/Mass_flux_700/summarize_r300_r500_midpoint.py
```

The Fig. R15b calculation rebuilds the nearshore groups from observed midpoint coast distances and recomputes 24-h flux changes and TC-bootstrap intervals from the bundled window records. It uses the archived Fig. 7h open-ocean reference and writes the three-group table to `Results_revision/Calculation/Mass_flux_700_R300_R500_midpoint`.

The exposure calculations reproduce the midpoint-distance and non-overlapping-window tables under the `intermediate` subdirectories of their outputs. The first-RW calculation uses shared whole-TC bootstrap draws for wind intensity, heavy-rainfall area, radial mass flux, convergence, ascent and convective rainfall. The sensitivity inputs under `Data/Processed/Revision/Sensitivity` retain the columns required for the sample calculations. The figure scripts also calculate statistics from numeric inputs when used by several figures, including the annual trends in Extended Data Fig. 10 and the basin and storm-level summaries in Main Fig. 3.

## Rerun the observational preprocessing

The original numbered workflows were retained and use the data layout below. The large provider archives and full intermediate grids need to be available locally for extraction. The bundled records and figure inputs support the shorter calculations above and the plotting workflow.

| Workflow | Order and inputs |
| --- | --- |
| `IBTrACS` | `RUN1` → `RUN2`. `Data/Raw/IBTrACS` for the best tracks and `Data/Raw/GSHHG` for the coastline shapefile. |
| `MSWEP` | `RUN1` → `RUN4`. Requires the prepared IBTrACS table and `Data/Raw/MSWEP`. `RUN3_BUILD_MSWEP_WINDOWS.py` also generates the overlap and TC translation speed tables. |
| `IMERG`, `CMORPH` | `RUN1` → `RUN4` in each folder. Requires the corresponding precipitation archive and prepared IBTrACS records. |
| `ERA5/W500`, `ERA5/W700`, `ERA5/Convergence`, `ERA5/Mass_flux` | Run the numbered scripts in each folder in order, with ERA5 inputs in `Data/Raw/ERA5`. The bootstrap output files feed into the figure scripts. |
| `ERA5/SST`, `ERA5/VWS`, `ERA5/RH600` | Run the numbered extraction, regional averaging, window and bootstrap stages in each folder after preparing the MSWEP records. |
| `ERA5/CP`, `First_RW` | The CP workflow extracts the 3-hourly ERA5 convective precipitation grids. `MSWEP/RUN_FIRST_RW_48H_TH30.py` builds the first-RW cohort. `First_RW/extract_outer_cp.py` extracts the outer-region convective precipitation for the fixed cohort. |
| `Motion_relative` | Run the MSWEP cohort preparation and composite, then the preparation and composite in `W500` and `Convergence`. The archive includes the MSWEP endpoint and window lists. ERA5 source files and their previously extracted native-grid reference files support the projection checks in the compositing scripts. |
| `Vorticity` | `calculate.py` and `calculate_r30.py` use the 850-hPa ERA5 vorticity files and the MSWEP grids to repeat the distance and vorticity comparisons. |
| `EXPOSURE` | Run `RUN1` to `RUN3`, then `RUN4_PRUE_EXISTING_POPULATION_POINTS.py`, `RUN5_FILTER_E_PRUE_BY_S_ON_E_COORDINATES.py` and `RUN6_COMPARE_POPULATION_SUMMARY_METHODS.py`. The workflow uses the matching MSWEP grid files, coastal RW/RI windows and LandScan data in `Data/Raw/LandScan`. The two comparison scripts default to the archived corrected tables and accept `--exposure-root` for recalculated tables. |
| `Mass_flux_700` | `compute_endpoints.py` or `compute_endpoints_batch.py` reprocesses the 200-km and 500-km boundary fluxes from the archived grid layout. `build_windows_bootstrap.py` calculates the corresponding summaries. `compute_f300.py` and `summarize_r300_r500.py` repeat the comparison for the 300-km and 500-km boundaries. |

Use the input constants at the top of each numbered script for the expected filenames and subdirectories. After regenerating the numbered MSWEP and ERA5 bootstrap outputs, copy those tables to the established plotting layout with `python Cal_code_revision/export_bootstrap_tables.py --output-root Results_revision/Calculation/Data`. Sample export scripts use the processed records documented above. The WRF figures start from the supplied diagnostics in `Data/WRF_revision/`.
