# Wakes in the Wild — FLORIS baseline

A tuned [FLORIS](https://github.com/NatLabRockies/floris) wake model for the Kaggle competition
[Wakes in the Wild: Hill of Towie](https://www.kaggle.com/competitions/wakes-in-the-wild).

| Version | Train score | April holdout | Public LB |
|---|---|---|---|
| v1: tuned FLORIS | 0.818 | 0.872 | 0.72110 |
| **v2: + wake travel time** | 0.748 | 0.770 | **0.69903** |
| v3: v2 + residual correction (T03, T11) | ~0.72 (CV) | — | 0.71494 |
| **v4: v2 + LiDAR L−R calibration** | L−R 19 → ~15.7 (CV) | — | **0.69868** |
| v5: v4 + power scale T03 ×1.09, T11 ×1.06 | — | — | 0.70080 |

## Model

- One two-turbine FLORIS 4.7 model per pair: GCH (Gauss velocity + Gauss deflection, secondary steering, yaw-added recovery).
- SWT-2.3-VS-82 power curve fitted from the training data (median upstream power per 0.5 m/s nacelle wind speed bin);
  thrust coefficient = `ct_scale × Cp`, capped.
- Inputs per minute: upstream nacelle wind speed, TI (clipped), yaw misalignment (sign flipped for FLORIS) and consensus
  wind direction plus a per-pair offset. Minute-scale direction uncertainty is integrated with Gauss–Hermite quadrature.
- Downstream power = measured upstream power × FLORIS `P_down / P_up`, which cancels anemometer calibration and
  air-density drift (the metric is normalised by upstream power too).
- ZXTM Left/Right LOS (T03→T07): FLORIS velocity sampled at hot-open's 126 m / 59 m probe points on T07 (T07 assumed
  facing the wind), projected on the beams. The LiDAR uses its own direction uncertainty, and an `lr_gain` (1.2) scales
  the predicted L−R about the mean — an empirical correction, not physics.

### v2: wake travel time

The downstream turbine responds to the wind that passed the upstream turbine about a minute earlier
(~400 m at ~8 m/s). Every upstream input (power multiplier, wind speed, direction, TI, yaw) is advected: a
Gaussian-weighted mean (std 0.75 min) over lags 0–8 min centred on spacing / wind speed. The LiDAR probes use the
shorter T03-to-probe distance (spacing − 126 m). Lags never cross a test period (each has an hour of history).

### v3: residual correction

FLORIS under-predicts T07 and T14 (mean error −0.15 and −0.10 of upstream power, largest at low wind speed),
likely terrain speed-up and turbine-to-turbine power-curve differences. `residual.py` fits a small gradient-boosted
model per pair on the scored error itself, from inflow features only (wind speed, direction relative to the pair
bearing, TI, upstream power) — **no yaw**, so the response to wake steering stays FLORIS's. It improved every
held-out month for T03→T07 and T11→T14 but hurt T07→T04, so T07 stays pure FLORIS. The bias shrinks from January to
April, so it was applied at 0.6 strength as a hedge — and still **hurt on the public leaderboard** (0.715 vs 0.699):
the winter bias does not carry over to the summer/autumn test periods. `predict.py` now defaults to strength 0.

### v4: LiDAR L−R calibration

A small gradient-boosted map from FLORIS's own L−R (%), the LiDAR-advected direction and T03's yaw misalignment to the
measured minute L−R. FLORIS still sets the mean LOS and how L−R responds to steering (T03 steers in training, with a
yaw spread like the test periods'). Leave-one-month-out: L−R RMSE 19.2/20.0/18.7/18.5 → 15.3/16.0/16.1/15.3, worth
~0.04 on the score — but the public LB moved only 0.0004, so the public periods likely hold few scored LiDAR blocks.

### Summer check with the open dataset (`ext_scada.py`, `season.py`)

10-minute SCADA from 2025 (`2025.zip` on Zenodo; AeroUp was complete on all turbines by May 2023) with direction
from the upstream yaw position, re-northed on the wake dip. T11→T14's under-prediction persists all year (≈ −0.13 in
summer too); T07's yaw northing is too unstable for the T07 pairs. Yet scaling T03/T11 power up (v5) or the residual
(v3) both scored worse on the public LB, so the public periods show less under-prediction than training.

## Tuned parameters (`tuned_params.json`)

Nelder–Mead on the overall training score: direction offsets per upstream turbine, `wd_std`, `ct_scale`, Gauss
`ka`/`kb`, deflection strength; then a grid over the two LiDAR parameters.

| Check | Score |
|---|---|
| Copy upstream (train, all months) | 1.217 |
| FLORIS defaults (train) | 0.880 |
| Tuned (train) | 0.818 |
| Tuned on Jan–Mar, scored on Apr (power params only) | 0.872 (defaults 0.927, copy 1.255) |
| T07→T08, 10-min approximation | 0.227 (copy 0.403) |

## Run

Requires Python ≤ 3.13 (numexpr has no 3.15 wheel yet).

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
# put the competition files in data/ (kaggle competitions download -c wakes-in-the-wild)
.venv/bin/python evaluate.py --toggle   # score defaults vs copy-upstream on training data
.venv/bin/python tune.py --holdout      # fit Jan–Mar, report Apr
.venv/bin/python tune.py                # fit all months -> tuned_params.json
.venv/bin/python predict.py tuned_params.json      # -> submission.csv = v4 (args: [residual_strength] [--no-lr] [--scale])
# optional summer check: download 2025.zip from Zenodo record 25017004 into ext/, then
.venv/bin/python ext_scada.py ext/2025.zip ext/scada_2025.parquet && .venv/bin/python season.py
```

## Notes

- The test periods appear to include wake steering (mean upstream yaw ≈ −6° for T03 and T11, −11° for T07→T08,
  though T07 never steers in training), so the deflection model matters.
- Data: Hill of Towie open dataset, CC BY 4.0 — https://zenodo.org/records/25017004
