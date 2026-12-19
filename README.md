# Wakes in the Wild — tuned FLORIS wake model

A physics-first entry to the Kaggle community competition
[**Wakes in the Wild: Hill of Towie**](https://www.kaggle.com/competitions/wakes-in-the-wild): predict the power of a
waked wind turbine, and the wake seen by a nacelle LiDAR, from the upstream turbine's data during a real wake
steering trial in Scotland.

The core model is [FLORIS](https://github.com/NatLabRockies/floris) 4.7 (Gauss-curl hybrid), tuned on the training
data, with the wake's travel time between turbines and a calibrated LiDAR asymmetry on top.

| | |
|---|---|
| **Final submission** | v4 — public leaderboard **0.69868** (2nd of 5 on 2026-12-19; leader 0.67051) |
| **Metric** | custom, lower is better (copy-upstream baseline 1.41392, hosts' FLORIS example 0.92054) |
| **Competition deadline** | 2027-06-16 |
| **Model type** | engineering wake model (FLORIS GCH) + small calibrations |

> The public leaderboard is scored on some whole scoring periods and the private one on the others, so the final
> ranking can differ from the public one.

---

## Contents

- [The challenge](#the-challenge)
- [Results](#results)
- [Model](#model)
- [What worked and what did not](#what-worked-and-what-did-not)
- [Repository layout](#repository-layout)
- [Reproduce](#reproduce)
- [Parameters](#parameters)
- [Limitations and next steps](#limitations-and-next-steps)
- [Data, licence and citation](#data-licence-and-citation)

---

## The challenge

Four turbine pairs at Hill of Towie (all Siemens SWT-2.3-VS-82: 2.3 MW, 82 m rotor, 59 m hub). For ten scoring
periods (2,910 minutes, June–November 2026) only the upstream turbine's minute data is given.

| Pair | Bearing | Spacing | Extra input | Predict |
|---|---|---|---|---|
| T03 → T07 | 209° | 389 m (4.7 D) | — | T07 power, and ZXTM LiDAR Left/Right LOS at 126 m |
| T11 → T14 | 238° | 404 m (4.9 D) | ZX300 ground LiDAR | T14 power |
| T07 → T08 | 276° | 501 m (6.1 D) | ZXTM on T07 | T08 power |
| T07 → T04 | 327° | 419 m (5.1 D) | ZXTM on T07 | T04 power |

Score = `0.25 × (RMSE_T03 + RMSE_T11 + RMSE_T07) / 0.4 + 0.25 × RMSE_L−R / 20`, where the power error is
(predicted − measured downstream power) / measured upstream power, capped at ±1, on minutes with the wind within ±15°
of the pair's bearing, upstream power in [250, 2250) kW and both turbines operating normally. The L−R term is the
Left−Right LOS asymmetry in percent, on 10-minute blocks. The scorer is in
[`hot-open`](https://pypi.org/project/hot-open/) (`hot_open.wake_model_challenge.scoring`).

Key fact: **the test periods appear to include active wake steering** — mean upstream yaw misalignment ≈ −6° for T03
and T11 and −11° for T07 → T08, although T07 never steers in the training data. A model of how the wake responds to
yaw is needed, which is why FLORIS is the backbone.

## Results

### Submissions

| Version | Change | Train score | April holdout | Public LB |
|---|---|---|---|---|
| — | copy upstream (hosts' baseline) | 1.217 | 1.255 | 1.41392 |
| v1 | tuned FLORIS | 0.818 | 0.872 | 0.72110 |
| v2 | + wake travel time | 0.748 | 0.770 | 0.69903 |
| v3 | v2 + residual power correction (T03, T11) | ≈ 0.72 (CV) | — | 0.71494 |
| **v4** | **v2 + LiDAR L−R calibration** | L−R ≈ 19 → 15.7 (CV) | — | **0.69868** |
| v5 | v4 + constant power scale (T03 ×1.09, T11 ×1.06) | — | — | 0.70080 |

*Train score*: the challenge metric on all scored training minutes (January–April 2026). *April holdout*: parameters
fitted on January–March, scored on April. *CV*: leave-one-month-out. The machine-readable history is in
[`results/submissions.csv`](results/submissions.csv).

### v4 on the training data, by term

| Term | Copy upstream | FLORIS defaults | v4 |
|---|---|---|---|
| Power RMSE, T03 → T07 | 0.414 | 0.367 | 0.335 |
| Power RMSE, T11 → T14 | 0.396 | 0.307 | 0.269 |
| Power RMSE, T07 (→ T04) | 0.361 | 0.268 | 0.213 |
| L−R RMSE (pct points) | 38.8 | 23.3 | ≈ 15.7 (CV) |

T07 → T08 can only be checked on 10-minute data (T08 has no 1 Hz power): RMSE 0.227 against 0.403 for copy-upstream
(v1 parameters).

## Model

**FLORIS, one two-turbine model per pair** (`wakes_floris.py`)

- GCH: Gauss velocity deficit, Gauss deflection, secondary steering, yaw-added recovery, Crespo–Hernández turbulence.
- Layout from the turbine metadata with `hot-open`'s own projection (true north).
- SWT-2.3-VS-82 power curve fitted from the training data (median upstream power per 0.5 m/s of nacelle wind speed,
  normal operation, |yaw| < 4°). Thrust coefficient `Ct = min(ct_scale × Cp, 0.85)`; cosine-loss yaw exponent 1.88.
- Inputs per minute: upstream nacelle wind speed, turbulence intensity (clipped to 0.04–0.25), yaw misalignment
  (sign flipped: FLORIS yaw is positive counter-clockwise) and consensus wind direction plus a per-turbine offset.
- Minute-scale direction uncertainty integrated with 5-point Gauss–Hermite quadrature.
- **Downstream power = measured upstream power × FLORIS `P_down / P_up`.** The ratio cancels anemometer
  recalibration and air-density changes, and the metric is normalised by upstream power too.

**Wake travel time** (v2)

The downstream turbine responds to the wind that passed the upstream one about a minute earlier (≈ 400 m at
≈ 8 m/s). Every upstream input is advected: a Gaussian-weighted mean (σ = 0.75 min) over lags 0–8 min centred on
`spacing / wind speed`. The LiDAR probes, ≈ 126 m upwind of T07, get the shorter delay `(spacing − 126 m) / wind
speed`. Lags never cross a test period (each comes with an hour of history either side).

**ZXTM LiDAR** (T03 → T07)

FLORIS streamwise velocity sampled at `hot-open`'s probe points for the 126 m range at hub height (T07 assumed facing
the wind; its yaw is not given for the test), projected on the beam directions. The LiDAR uses its own direction
uncertainty (3°). v4 then replaces FLORIS's L−R with a small gradient-boosted map from FLORIS's own L−R, the advected
direction and T03's yaw to the measured L−R (`residual.py`); FLORIS still sets the mean LOS.

## What worked and what did not

| Idea | Outcome |
|---|---|
| Tuning FLORIS (offsets, Ct, wake expansion, deflection) | 0.880 → 0.818 train; public 0.721 |
| Ratio to measured upstream power instead of absolute power | key for robustness to calibration drift |
| **Wake travel time** | 0.818 → 0.748 train, 0.872 → 0.770 April holdout, public 0.699 |
| Separate LiDAR direction uncertainty + L−R gain | fixed FLORIS's ≈ 2× too-weak L−R amplitude (slope 0.5 → 1.0) |
| **LiDAR L−R calibration (v4)** | CV L−R ≈ 19 → 15.7 in every held-out month; public moved only 0.0004, so the public periods probably hold few LiDAR blocks |
| Residual power correction, no yaw features (v3) | helped every held-out training month for T03/T11, **hurt** public (0.715) |
| Constant power scale for T03/T11 (v5) | helped CV, slightly **hurt** public (0.701) |
| 2025 summer SCADA check (`season.py`) | T11 → T14 under-prediction persists all year in 2025 (≈ −0.13); T07's yaw northing too unstable for the T07 pairs |

The training-period under-prediction of T07 and T14 (−0.15 and −0.10 of upstream power) shrinks from January to
April 2026 and is not rewarded on the public periods, so the final submission keeps power pure FLORIS.

## Repository layout

| File | Purpose |
|---|---|
| `wakes_floris.py` | Turbine definition, layout, `PairModel` (FLORIS per pair, LiDAR sampling), wake travel-time advection |
| `evaluate.py` | Scores a parameter set on the training data with `hot-open`'s scorer, against copy-upstream |
| `tune.py` | Nelder–Mead tuning of the FLORIS parameters, grid for the LiDAR parameters; `--holdout` fits Jan–Mar and reports Apr |
| `residual.py` | Optional residual power correction (v3) and the LiDAR L−R calibration (v4) |
| `predict.py` | Writes `submission.csv` from `tuned_params.json` (v4 by default) |
| `ext_scada.py` | Extracts a lean 10-minute SCADA table for the six challenge turbines from an open-dataset year zip |
| `season.py` | Tracks the model's bias by month on that SCADA |
| `tuned_params.json` | Final parameters (v2/v4); `tuned_params_v1.json` holds v1's |
| `results/submissions.csv` | Every submission with its scores and description |

## Reproduce

Python 3.12 or 3.13 (FLORIS's `numexpr` dependency has no Python 3.15 wheel yet).

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt

# competition data into data/ (accept the rules on Kaggle first)
kaggle competitions download -c wakes-in-the-wild -p data && unzip data/wakes-in-the-wild.zip -d data

.venv/bin/python evaluate.py --toggle        # score on training data, split by steering on/off
.venv/bin/python tune.py --holdout           # fit Jan–Mar, report April
.venv/bin/python tune.py                     # fit all months -> tuned_params.json (~30 min)
.venv/bin/python predict.py tuned_params.json   # -> submission.csv (v4)
```

`predict.py` options: `predict.py [params.json] [residual_strength] [--no-lr] [--scale]` — residual strength
(default 0) for v3, `--no-lr` for v2, `--scale` for v5.

Optional summer check (≈ 1.6 GB download from the open dataset):

```bash
mkdir -p ext && curl -L -o ext/2025.zip "https://zenodo.org/records/25017004/files/2025.zip?download=1"
.venv/bin/python ext_scada.py ext/2025.zip ext/scada_2025.parquet
.venv/bin/python season.py
```

A full training-set evaluation takes a few seconds; `tune.py` makes ~220 evaluations.

## Parameters

From `tuned_params.json`:

| Parameter | Value | Meaning |
|---|---|---|
| `off_T03`, `off_T11`, `off_T07` | +1.96°, +1.15°, +0.26° | added to the consensus wind direction (wake centre vs bearing) |
| `wd_std` | 1.15° | minute-scale direction uncertainty for power |
| `ct_scale` | 2.08 | `Ct = min(ct_scale × Cp, 0.85)` |
| `vel_ka`, `vel_kb` | 0.175, 0.0068 | Gauss wake expansion `k = ka × TI + kb` (FLORIS defaults 0.38, 0.004) |
| `defl_scale` | 1.38 | multiplies the Gauss deflection `ka` (stronger deflection than default) |
| `lidar_wd_std` | 3.0° | direction uncertainty for the LiDAR probes |
| `lr_gain` | 1.2 | scales FLORIS's L−R before the v4 calibration |
| `adv_factor`, `adv_sigma` | 1.0, 0.75 min | wake advection speed / wind speed, and smoothing |

The narrower, slower-expanding wake than FLORIS's defaults (`ka` 0.175) and the stronger deflection are what the
data asks for at 4.7–5.1 rotor diameters.

## Limitations and next steps

- **T07 never steers in training**, but T07 → T08 does in the test (≈ −11°): that pair rests entirely on FLORIS's
  deflection model and the shared `defl_scale`.
- **Season shift**: training is January–April, the test June–November, mostly evenings and nights (more stable
  air, stronger wakes). The power bias seen in training does not carry over to the public periods.
- One parameter set is shared by all pairs; per-pair wake parameters, or an ensemble of parameter sets, may help.
- T07's yaw position is not given for the test, so the LiDAR assumes T07 faces the wind.
- The ZX300 (T11 → T14) and ZXTM (T07 pairs) inflow data in the test files are not used yet: shear, veer and an
  independent wind direction could sharpen those pairs.

## Data, licence and citation

- Competition data: derived from the Hill of Towie open dataset, released by RES on behalf of TRIG under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Please cite it: **Hill of Towie wind farm open dataset**,
  https://zenodo.org/records/25017004. No data is included in this repository.
- Per the competition rules, no Hill of Towie data from after 2026-04-30 is used other than the competition's own files.
- Code: [MIT licence](LICENSE). The data is not covered by it (CC BY 4.0, see above). If this repository is made public
  during the competition, Kaggle's rules also require the code to be shared on Kaggle (notebook or forum).
- How to cite this repository: see [`CITATION.cff`](CITATION.cff).
- Built with AI assistance (Claude Code); the hosts ask entrants to say what kind of model they used — this one is an
  engineering wake model (FLORIS) with small data-driven calibrations.
