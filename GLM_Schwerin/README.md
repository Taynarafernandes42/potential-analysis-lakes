# GLM_Schwerin

GLM 4.0.0 model of the inner basin of Lake Schwerin (1994-2020), with and without a lake-source heat pump, for the
paper *Assessing German Lakes as Heat Sources for Large-Scale Heat Pumps: From Theoretical Thermal Potential to
Economic Feasibility* (Energy Nexus, under review). The case study uses `schwerin_case_study.py` in the root of this
repository.

## Data

The input data, the GLM 4.0.0 executable (Windows) and the results are on Zenodo (10.5281/zenodo.24714243). Unzip
`inputs.zip`, `results.zip` and `glm_4.0.0.zip` into this folder.

The observed temperature profiles and the bathymetry of Lake Schwerin are not public and can be requested from
LUNG M-V. They are only needed for the calibration and the comparison with observations (`observations/Temp.csv`).

## Run

```
pip install -r requirements.txt
python run_all.py
```

This runs all steps in 10-20 minutes and writes the results to `results/`. `python run_all.py --calibrate` also
runs the calibration (needs R with glmtools and the observed profiles). On systems other than Windows, build GLM
4.0.0 and set `GLM_EXEC` to it. On Windows, keep the path of the repository short (under about 120 characters).

## Folders

| | |
|---|---|
| `scripts/` | the steps, numbered in the order they run |
| `src/` | code used by the scripts; all settings are in `src/settings.py` |
| `templates/` | GLM namelist templates |
| `preprocessing/` | how the input files were made (downloads, hypsograph) |

## Licence

Data: DWD, ERA5 and HydroLAKES, CC BY 4.0.
