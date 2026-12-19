"""Score the FLORIS baseline (and the copy-upstream baseline) on the training data with hot-open's scorer."""

from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd
from hot_open.wake_model_challenge.scoring import overall_score, score_training, score_training_by

import wakes_floris as wf

PAIRS = list(wf.TRAIN_FILES)


def copy_upstream(d: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=d.index)
    out["downstream_power_kW"] = d.upstream_power_kW
    out[wf.LOS_COLS[0]] = d.upstream_nacelle_wind_speed_ms
    out[wf.LOS_COLS[1]] = d.upstream_nacelle_wind_speed_ms
    return out


_CACHE: dict = {}


def _inputs_cache(pair: str, params: wf.Params) -> pd.DataFrame:
    """Model inputs on the full contiguous training table (lags need the unscored minutes too)."""
    key = (pair, params.adv_factor, params.adv_sigma)
    if key not in _CACHE:
        _CACHE[key] = wf.model_inputs(wf.load_train(pair), pair, params)
    return _CACHE[key]


def evaluate(
    params: wf.Params,
    subsample: int | None = None,
    by_toggle: bool = False,
    seed: int = 0,
    months: list[int] | None = None,
):
    pc, xy = wf.empirical_power_curve(), wf.layout()
    terms, base_terms, preds = {}, {}, {}
    for pair in PAIRS:
        d = wf.scored_subset(pair)
        if months is not None:
            d = d[d.index.month.isin(months)]
        if subsample and len(d) > subsample:
            d = d.sample(subsample, random_state=seed).sort_index()
        x = _inputs_cache(pair, params).loc[d.index]
        m = wf.PairModel(pair, params, pc, xy)
        p = m.predict(x, lidar=pair == "T03->T07")
        p = p.reindex(columns=["downstream_power_kW", *wf.LOS_COLS])
        preds[pair] = p
        terms |= score_training(p, truth=d)
        base_terms |= score_training(copy_upstream(d), truth=d)
        if by_toggle:
            lab = np.where(d.upstream_toggle_on, "steering on", np.where(d.upstream_toggle_off, "steering off", None))
            for k, v in score_training_by(p, truth=d, by=pd.Series(lab, index=d.index)).items():
                print(f"  {pair:9s} {k:13s}", {kk: round(vv, 4) for kk, vv in v.items() if "rmse" in kk})
    return terms, base_terms, preds


def show(name, terms):
    keys = ["power_rmse_T03", "power_rmse_T11", "power_rmse_T07", "lr_rmse_pct_points"]
    print(f"{name:22s} score={overall_score(terms):.4f}  " + "  ".join(f"{k}={terms[k]:.4f}" for k in keys))


if __name__ == "__main__":
    t0 = time.time()
    terms, base, _ = evaluate(wf.Params(), by_toggle="--toggle" in sys.argv)
    show("copy-upstream", base)
    show("FLORIS default", terms)
    print(f"{time.time() - t0:.0f}s")
