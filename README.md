# TC-RW-rainfall-outward

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24783985.svg)](https://doi.org/10.5281/zenodo.24783985)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

This repository accompanies the manuscript **“Rapid weakening of tropical cyclones shifts rainfall outward.”** It contains the calculation and plotting code for the manuscript, Extended Data and point-by-point response. The workflow examines how the radial distribution of tropical cyclone heavy rainfall changes during rapid weakening (RW).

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

## Reproducing the calculation workflow

The calculation workflow is provided under `Cal_code_revision/`. Scripts beginning with `RUN1`, `RUN2`, and so forth should generally be run in ascending numerical order within each subdirectory. Install the calculation dependencies from the repository root.

```bash
python -m pip install -r requirements-calculation.txt
```

The main processing stages follow this order.

```text
IBTrACS preparation
        ↓
Rainfall extraction and 24-h window construction
        ↓
Environmental and dynamical-variable processing
        ↓
Bootstrap and other statistical analyses
        ↓
Population-exposure analysis
        ↓
Figure and table generation
```

- `Cal_code_revision/IBTrACS/` prepares the best-track data, coastline distances and tropical cyclone motion.
- `Cal_code_revision/MSWEP/` performs the primary rainfall analysis.
- `Cal_code_revision/IMERG/` and `Cal_code_revision/CMORPH/` support the rainfall-product sensitivity analyses.
- `Cal_code_revision/ERA5/` processes environmental variables and atmospheric diagnostics, including SST, RH, VWS, vertical motion, convergence and radial mass flux.
- `Cal_code_revision/EXPOSURE/` performs the population-exposure analysis.

Full preprocessing requires the original provider files under `Data/Raw/`. The processed archive supplies the inputs for the prepared-record analyses, figures and table. See the [calculation guide](Cal_code_revision/README.md) for input paths and detailed instructions.

## Citation and license

If you use the code, data or results, please cite the manuscript and the [Zenodo archive](https://doi.org/10.5281/zenodo.24783985).

The original study code is released under the [MIT License](LICENSE). Third-party datasets remain subject to their providers’ terms.
