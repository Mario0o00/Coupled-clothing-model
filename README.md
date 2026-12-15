# Coupled clothing heat and moisture model

This repository contains the main Python implementation of a coupled JOS3
skin-clothing heat and moisture model. The model conserves the physiological
sweat source across exposed skin, the skin-clothing interface and clothing,
while updating clothing temperature, moisture composition, wetted area and
the local boundary conditions supplied to JOS3.

## Files

- `coupled_clothing_model.py`: model implementation and public configuration
  helpers.
- `requirements.txt`: pinned Python dependencies.

The released implementation follows one calculation route. Skin-side water
storage and migration, contact-dependent fabric uptake, directional wetting-
front propagation, inter-patch redistribution, finite clothing capacity,
dripping, pore-vapor and fiber-bound water, constrained clothing evaporation
and latent-heat feedback to JOS3 are active parts of that route.

## Installation

Python 3.11 or 3.12 is recommended.

```bash
python -m venv .venv
```

On Windows:

```powershell
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On Linux or macOS:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Minimal example

```python
import coupled_clothing_model as ccm

patches = ccm.build_patches_for_coverage(
    ccm.make_default_patch(),
    "short_sleeve_shorts",
)

config = ccm.CouplingConfig(
    person=ccm.PersonConfig(
        height=1.75,
        weight=70.0,
        age=30,
        sex="male",
    ),
    segments=[
        ccm.SegmentConfig(
            duration_s=3600,
            dtime_s=60,
            ta=35.0,
            tr=35.0,
            rh=70.0,
            va=0.2,
            icl=0.5,
            par=2.0,
        )
    ],
    patches=patches,
)

segment_results, patch_results, whole_body = ccm.run_coupled_model(config)
```

`par` is the JOS3 physical activity ratio, not a MET value. Environmental and
clothing inputs may be supplied as scalars or body-part mappings where accepted
by `SegmentConfig`.

## Returned data

`run_coupled_model` returns three objects:

1. `segment_results`: a long-format `pandas.DataFrame` containing regional
   physiological, clothing and water-pathway states.
2. `patch_results`: a dictionary of regional data frames keyed by JOS3 body
   part.
3. `whole_body`: a `pandas.DataFrame` containing whole-body temperatures,
   clothing moisture, sweat pathways and mass-balance residuals.

No files are written automatically. The caller controls any downstream export
or analysis.

