# Wakes in the Wild — FLORIS baseline

A tuned [FLORIS](https://github.com/NatLabRockies/floris) wake model for the Kaggle competition
[Wakes in the Wild: Hill of Towie](https://www.kaggle.com/competitions/wakes-in-the-wild).

**Public leaderboard: 0.72110** (training score 0.818 with the hot-open scorer; copy-upstream 1.217).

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
.venv/bin/python predict.py             # -> submission.csv
```

## Notes

- The test periods appear to include wake steering (mean upstream yaw ≈ −6° for T03 and T11, −11° for T07→T08,
  though T07 never steers in training), so the deflection model matters.
- Data: Hill of Towie open dataset, CC BY 4.0 — https://zenodo.org/records/25017004
