"""Tune the FLORIS wake parameters for one pair at a time (per-pair Ct, wake expansion, deflection, offset).

Usage: python tune_pair.py PAIR [--holdout]   e.g. "T11->T14"; --holdout fits Jan-Mar and reports April.
Writes tuned_pair_<U>.json (all months) with the same keys as tuned_params.json plus the pair's own values.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
from hot_open.wake_model_challenge.scoring import score_training
from scipy.optimize import minimize

import wakes_floris as wf
from evaluate import _inputs_cache
from predict import load_params

warnings.filterwarnings("ignore")
NAMES = ["off", "ct_scale", "vel_ka", "vel_kb", "defl_scale", "wd_std"]
SCALE = np.array([1.5, 0.2, 0.05, 0.003, 0.3, 0.5])
LO = np.array([-15, 1.0, 0.02, 0.0, 0.2, 0.3])
HI = np.array([15, 2.6, 1.0, 0.03, 4.0, 8.0])
BASE = load_params(Path("tuned_params.json"))
TERM = {"T03->T07": "power_rmse_T03", "T11->T14": "power_rmse_T11", "T07->T04": "power_rmse_T07"}


def x0(pair):
    return np.array([BASE.wd_offset[pair], BASE.ct_scale, BASE.vel_ka, BASE.vel_kb, BASE.defl_scale, BASE.wd_std])


def to_params(pair, x) -> wf.Params:
    x = np.clip(x, LO, HI)
    p = wf.Params(**{**BASE.__dict__})
    p.wd_offset = dict(BASE.wd_offset) | {pair: x[0]}
    p.ct_scale, p.vel_ka, p.vel_kb, p.defl_scale, p.wd_std = x[1:]
    return p


_PC, _XY = wf.empirical_power_curve(), wf.layout()


def rmse(pair, params, months=None) -> float:
    d = wf.scored_subset(pair)
    if months is not None:
        d = d[d.index.month.isin(months)]
    p = wf.PairModel(pair, params, _PC, _XY).predict(_inputs_cache(pair, params).loc[d.index])
    p = p.reindex(columns=["downstream_power_kW", *wf.LOS_COLS])
    return score_training(p, truth=d)[TERM[pair]]


def fit(pair, months=None, maxfev=150):
    start = x0(pair)

    def obj(z):
        s = rmse(pair, to_params(pair, start + z * SCALE), months)
        if s < obj.best:
            obj.best = s
            print(f"  {s:.4f}", dict(zip(NAMES, np.round(np.clip(start + z * SCALE, LO, HI), 4))), flush=True)
        return s

    obj.best = np.inf
    n = len(start)
    r = minimize(obj, np.zeros(n), method="Nelder-Mead",
                 options={"maxfev": maxfev, "xatol": 1e-2, "fatol": 1e-4,
                          "initial_simplex": np.vstack([np.zeros(n), np.eye(n)])})
    return np.clip(start + r.x * SCALE, LO, HI)


if __name__ == "__main__":
    pair = sys.argv[1]
    if "--holdout" in sys.argv:
        x = fit(pair, months=[1, 2, 3])
        print(pair, "April: shared v4", round(rmse(pair, BASE, [4]), 4), "per-pair", round(rmse(pair, to_params(pair, x), [4]), 4))
    else:
        x = fit(pair)
        print(pair, "all: shared v4", round(rmse(pair, BASE), 4), "per-pair", round(rmse(pair, to_params(pair, x)), 4))
        json.dump(dict(zip(NAMES, x.tolist())), open(f"tuned_pair_{pair.split('->')[0]}.json", "w"), indent=1)
