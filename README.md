# TC-RW-rainfall-outward

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24783985.svg)](https://doi.org/10.5281/zenodo.24783985)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

This repository accompanies the revised manuscript **“Rapid weakening of tropical cyclones shifts rainfall outward.”** It contains the calculation and plotting code for the manuscript, Extended Data and point-by-point response. The workflow examines how the radial distribution of tropical cyclone heavy rainfall changes during rapid weakening (RW).

## Get the data and archived results

Download `Data.rar` from the [revised Zenodo record](https://doi.org/10.5281/zenodo.24783985). The archive contains the processed inputs, shared plotting code, schematic artwork and extracted WRF diagnostics. Place the archive next to `run_all.py` and extract it with 7-Zip from the repository root.

```bash
7z x Data.rar
```

The extraction creates the `Data/` directory. `Results_revision.rar` contains the archived figures, table image and run log. It is optional for reproducing the outputs. Extract it into the repository root with `7z x Results_revision.rar` to view the archived results.

## Set up the environment

The workflow was tested with Python 3.9.21 in Linux under WSL. Install Arial so Matplotlib can use the same font as the submitted figures. Run the following commands from the repository root to create the environment and install the tested drawing dependencies.

```bash
conda create -n xin python=3.9.21 pip
conda activate xin
python -m pip install -r requirements-tested.txt
```

## Generate the figures and table

```bash
python run_all.py
```

The runner generates **29 figures in both PDF and PNG** and **Extended Data Table 1 in PNG**. Progress is printed to the terminal and script output is recorded in `Results_revision/run.log`.

| Output directory | Contents |
| --- | --- |
| `Results_revision/Main manuscript/` | Main Figs. 1–3 |
| `Results_revision/Extended Data/` | Extended Data Figs. 1–10 and Extended Data Table 1 |
| `Results_revision/Point by point response/` | Figs. R1–R16 |

Scripts can also be run individually. For example, these commands generate Main Fig. 2, Extended Data Fig. 10, Extended Data Table 1 and the two exposure figures in the point-by-point response.

```bash
python "Plot_code_revision/Main manuscript/MAIN_FIG2.py"
python "Plot_code_revision/Extended Data/EXTENDED_DATA_FIG10.py"
python "Plot_code_revision/Extended Data/EXTENDED_DATA_TABLE1.py"
python "Plot_code_revision/Point by point response/FIG_R10.py"
python "Plot_code_revision/Point by point response/FIG_R11.py"
```

Main Fig. 2 and Extended Data Fig. 10 assemble their data panels in memory and export each figure as a single PDF and PNG. The two schematics are supplied as artwork in `Data/Figure_data/Revision/Schematic_figure/`. The WRF figures use the extracted model diagnostics in `Data/WRF_revision/`. The Table 1 script also prints the underlying statistics.

## Repository layout

```text
TC-RW-rainfall-outward/
├── Cal_code_revision/              # Observational processing and statistics
├── Plot_code_revision/
│   ├── Main manuscript/            # Main figure scripts
│   ├── Extended Data/              # Extended Data figure and table scripts
│   └── Point by point response/    # Reviewer-response figure scripts
├── Data/                           # Extracted from Data.rar
│   ├── Figure_data/                # Processed figure inputs and schematics
│   ├── Intermediate/               # Selected intermediate records
│   ├── Processed/                  # Observational and reanalysis records
│   ├── Support/                    # Shared plotting helpers and panel code
│   └── WRF_revision/               # Extracted diagnostics from the WRF experiments
├── Results_revision/               # Archived or regenerated outputs
├── run_all.py
├── requirements-tested.txt
├── requirements-calculation.txt
└── LICENSE
```

## Recompute the observational analyses

Install the calculation dependencies to rerun analyses from the supplied records.

```bash
python -m pip install -r requirements-calculation.txt
python Cal_code_revision/First_RW/rebuild_composites.py --output-dir Results_revision/Calculation/First_RW_384
```

The example regenerates five first-RW composite tables for 384 tropical cyclones. The [calculation guide](Cal_code_revision/README.md) documents the sensitivity tests, exposure comparisons, radial mass-flux calculations and the numbered preprocessing stages. The full preprocessing workflow requires the original provider files under `Data/Raw/`, including IBTrACS, MSWEP, IMERG, CMORPH, ERA5, the GSHHG coastline and LandScan. The processed archive supports figure generation and the prepared-record workflows listed in the calculation guide.

## Citation and license

If you use the code, data or results, please cite the manuscript and the [Zenodo archive](https://doi.org/10.5281/zenodo.24783985).

The original study code is released under the [MIT License](LICENSE). Third-party datasets remain subject to their providers’ terms.
