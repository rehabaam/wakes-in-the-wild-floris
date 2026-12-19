"""Tune the FLORIS baseline's parameters on the training data with Nelder-Mead.

Usage: python tune.py [--holdout]   (--holdout: fit on Jan-Mar, report Apr; otherwise fit on all months)
"""

from __future__ import annotations

import json
import sys
import warnings

import numpy as np
from hot_open.wake_model_challenge.scoring import overall_score, score_training
from scipy.optimize import minimize

import wakes_floris as wf
from evaluate import evaluate, show

warnings.filterwarnings("ignore")
NAMES = ["off_T03", "off_T11", "off_T07", "wd_std", "ct_scale", "vel_ka", "vel_kb", "defl_scale"]
X0 = np.array([1.87, 1.25, 0.0, 1.77, 2.09, 0.177, 0.0061, 1.30])  # previous optimum (no travel time)
SCALE = np.array([1.5, 1.5, 1.5, 1.0, 0.2, 0.05, 0.003, 0.2])
LO = np.array([-15, -15, -15, 0.5, 1.0, 0.05, 0.0, 0.2])
HI = np.array([15, 15, 15, 12.0, 2.6, 1.0, 0.03, 3.0])


ADV = {"adv_factor": 1.0, "adv_sigma": 0.75}  # wake travel time, from a grid search


def to_params(z: np.ndarray, **lidar) -> wf.Params:
    x = np.clip(X0 + z * SCALE, LO, HI)
    return wf.Params(
        **ADV,
        **lidar,
        wd_offset={"T03->T07": x[0], "T11->T14": x[1], "T07->T04": x[2], "T07->T08": x[2]},
        wd_std=x[3],
        ct_scale=x[4],
        vel_ka=x[5],
        vel_kb=x[6],
        defl_scale=x[7],
    )


def fit(months=None, maxfev=220):
    def obj(z):
        try:
            s = overall_score(evaluate(to_params(z), months=months)[0])
        except Exception as e:  # noqa: BLE001
            print("fail", e)
            return 10.0
        obj.n += 1
        if s < obj.best:
            obj.best = s
            print(f"{obj.n:4d} {s:.4f}", dict(zip(NAMES, np.round(np.clip(X0 + z * SCALE, LO, HI), 4))), flush=True)
        return s

    obj.n, obj.best = 0, np.inf
    n = len(X0)
    simplex = np.vstack([np.zeros(n), np.eye(n)])  # one SCALE step per parameter
    r = minimize(
        obj,
        np.zeros(n),
        method="Nelder-Mead",
        options={"maxfev": maxfev, "xatol": 1e-2, "fatol": 1e-4, "initial_simplex": simplex},
    )
    return r.x


def lr_rmse(params: wf.Params, months=None) -> float:
    """L-R RMSE of T03->T07 alone (the LiDAR parameters change nothing else)."""
    pc, xy = wf.empirical_power_curve(), wf.layout()
    d = wf.scored_subset("T03->T07")
    if months is not None:
        d = d[d.index.month.isin(months)]
    from evaluate import _inputs_cache

    p = wf.PairModel("T03->T07", params, pc, xy).predict(_inputs_cache("T03->T07", params).loc[d.index], lidar=True)
    return score_training(p.reindex(columns=["downstream_power_kW", *wf.LOS_COLS]), truth=d)["lr_rmse_pct_points"]


def fit_lidar(z, months=None):
    """Stage 2: physics first (LiDAR direction uncertainty), then the L-R gain on top."""
    best = (np.inf, None)
    for s in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]:
        r = lr_rmse(to_params(z, lidar_wd_std=s), months)
        print(f"  lidar_wd_std={s:.1f} lr_gain=1.0  L-R RMSE={r:.2f}", flush=True)
        best = min(best, (r, s))
    s = best[1]
    best_g = (best[0], 1.0)
    for g in [1.2, 1.4, 1.6, 1.8, 2.0, 2.3, 2.6]:
        r = lr_rmse(to_params(z, lidar_wd_std=s, lr_gain=g), months)
        print(f"  lidar_wd_std={s:.1f} lr_gain={g:.1f}  L-R RMSE={r:.2f}", flush=True)
        best_g = min(best_g, (r, g))
    return {"lidar_wd_std": s, "lr_gain": best_g[1]}


if __name__ == "__main__":
    if "--holdout" in sys.argv:
        z = fit(months=[1, 2, 3])
        lid = fit_lidar(z, months=[1, 2, 3])
        print("lidar", lid)
        show("power-only tune (Apr)", evaluate(to_params(z), months=[4])[0])
        p = to_params(z, **lid)
        show("default   (Apr)", evaluate(wf.Params(), months=[4])[0])
        t, b, _ = evaluate(p, months=[4])
        show("copy-upstream (Apr)", b)
        show("tuned J-M (Apr)", t)
    else:
        z = fit()
        lid = fit_lidar(z)
        p = to_params(z, **lid)
        x = np.clip(X0 + z * SCALE, LO, HI)
        json.dump(dict(zip(NAMES, x.tolist())) | lid | ADV, open("tuned_params.json", "w"), indent=1)
        show("tuned (all)", evaluate(p, by_toggle=True)[0])
