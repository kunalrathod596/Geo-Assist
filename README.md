# Geo-Assist

Geo-Assist helps the geoscientist with data QC, log prediction and classification
using ML and DL, petrophysical calculations such as mineralogical logs, a 3D
volume viewer, and partial-stack conditioning for multi-vintage data used in
pre-stack seismic inversion.

Rule of the project: **assist, don't automate.** Checks only *flag*. Nothing in
your data changes until you choose a fix, and every change is written into the
file's history.

| Module | Status |
|---|---|
| 1. Well log import and QC (LAS, CSV) | ready, see [docs/module1_log_qc.md](docs/module1_log_qc.md) |
| 2. ML/DL log prediction and facies | planned |
| 3. Partial angle stack correction | planned |
| 4. Mineralogy solver (Vsh, Vqtz) | planned |
| 5. GMM clustering | planned |
| 6. 3D visualisation (PyVista) | planned |
| Net-to-gross maps from a facies volume (SEG-Y) | test release, see [docs/net_to_gross.md](docs/net_to_gross.md) |

## Quick start

You need Python 3.10 or newer and Git. On Windows, use **WSL2 Ubuntu**
(`wsl --install` in an admin PowerShell, then open "Ubuntu") or **Miniconda**.
On Linux, use a terminal.

```bash
git clone https://github.com/kunalrathod596/Geo-Assist.git
cd Geo-Assist
python3 -m venv .venv
source .venv/bin/activate        # Windows cmd/PowerShell: .venv\Scripts\activate
pip install -e .
geoassist --help
```

With Miniconda instead of venv: `conda create -n geoassist python=3.11`, then
`conda activate geoassist`, then `pip install -e .` in the `Geo-Assist` folder.

Run QC on a folder of wells:

```bash
geoassist logs qc /path/to/your/las_folder -o qc_report
```

Open `qc_report/QC_SUMMARY.md` first. The **depth-grid gate** at the top says
PASS, WARN or FAIL for each well. FAIL means the curves sit on different depth
grids, so regrid before combining them:

```bash
geoassist logs qc /path/to/your/las_folder -o qc_regridded --regrid 0.1524
```

On WSL your Windows drives are under `/mnt/c/...`, e.g.
`/mnt/c/Users/<you>/Documents/wells`.

No real wells? Make synthetic ones: `python examples/make_demo_data.py demo_data`.

## Run the tests

```bash
pip install -e ".[test]"
pytest -q
```

## Data stays out of the repo

`.gitignore` blocks LAS, SEGY, CSV and notebook files, and QC output folders,
so well and seismic data are never pushed by accident. Keep data in a folder
outside the repository and pass its path to the commands.
