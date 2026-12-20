"""Write a submission.

Usage: python predict.py [params.json] [residual_strength] [--no-lr] [--scale] [--pair T03 ...] [--scale-pair T11=1.10 ...]
       [--out FILE]

--pair U       power of U's pair from tuned_pair_U.json (per-pair wake parameters, tune_pair.py); LiDAR stays shared
--scale-pair   multiply one pair's downstream power by a constant
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from hot_open.wake_model_challenge.scoring import validate_submission

import residual as rs
import wakes_floris as wf

ROOT = Path(__file__).parent


def _opts(flag: str) -> list[str]:
    return [sys.argv[i + 1] for i, a in enumerate(sys.argv[:-1]) if a == flag]


def pair_params(base: wf.Params, upstream: str) -> tuple[str, wf.Params]:
    """Shared parameters with one pair's own wake parameters (tune_pair.py) on top."""
    pair = {"T03": "T03->T07", "T11": "T11->T14", "T07": "T07->T04"}[upstream]
    x = json.loads((ROOT / f"tuned_pair_{upstream}.json").read_text())
    p = wf.Params(**base.__dict__)
    p.wd_offset = dict(base.wd_offset) | {pair: x["off"]}
    p.ct_scale, p.vel_ka, p.vel_kb, p.defl_scale, p.wd_std = (
        x["ct_scale"], x["vel_ka"], x["vel_kb"], x["defl_scale"], x["wd_std"])
    return pair, p


def load_params(path: Path) -> wf.Params:
    x = json.loads(path.read_text())
    return wf.Params(
        wd_offset={"T03->T07": x["off_T03"], "T11->T14": x["off_T11"], "T07->T04": x["off_T07"], "T07->T08": x["off_T07"]},
        wd_std=x["wd_std"],
        ct_scale=x["ct_scale"],
        vel_ka=x["vel_ka"],
        vel_kb=x["vel_kb"],
        defl_scale=x["defl_scale"],
        lidar_wd_std=x.get("lidar_wd_std", x["wd_std"]),
        lr_gain=x.get("lr_gain", 1.0),
        adv_factor=x.get("adv_factor"),
        adv_sigma=x.get("adv_sigma", 0.7),
        adv_inputs=x.get("adv_inputs", True),
    )


RESIDUAL_PAIRS = ("T03->T07", "T11->T14")  # where leave-one-month-out showed a gain; T07 stays pure FLORIS


def fit_residuals(params: wf.Params, pc, xy, shrink: float) -> dict:
    """Fit the residual correction for each RESIDUAL_PAIRS pair on all its scored training minutes."""
    if shrink <= 0:
        return {}
    models = {}
    for pair in RESIDUAL_PAIRS:
        d = wf.scored_subset(pair)
        x = wf.model_inputs(wf.load_train(pair), pair, params).loc[d.index]
        p = wf.PairModel(pair, params, pc, xy).predict(x)
        models[pair] = rs.fit(x, p.downstream_power_kW, d, pair)
    return models


POWER_SCALE = {"T03->T07": 1.09, "T11->T14": 1.06}  # half the fitted factor; see README


def fit_lr_calibration(params: wf.Params, pc, xy):
    pair = "T03->T07"
    d = wf.scored_subset(pair)
    x = wf.model_inputs(wf.load_train(pair), pair, params).loc[d.index]
    p = wf.PairModel(pair, params, pc, xy).predict(x, lidar=True)
    return rs.fit_lr(x, p, d)


def main() -> None:
    pos = [a for i, a in enumerate(sys.argv[1:], 1) if not a.startswith("--") and not sys.argv[i - 1].startswith("--")]
    params = load_params(Path(pos[0]) if pos else ROOT / "tuned_params.json")
    shrink = float(pos[1]) if len(pos) > 1 else 0.0
    own = dict(pair_params(params, u) for u in _opts("--pair"))
    scale_pair = {k: float(v) for k, v in (o.split("=") for o in _opts("--scale-pair"))}
    scale_pair = {{"T03": "T03->T07", "T11": "T11->T14", "T07": "T07->T04"}.get(k, k): v for k, v in scale_pair.items()}
    out = ROOT / (_opts("--out") or ["submission.csv"])[0]
    use_lr = "--no-lr" not in sys.argv
    use_scale = "--scale" in sys.argv
    test = pd.read_parquet(wf.DATA / "test.parquet")
    pc, xy = wf.empirical_power_curve(), wf.layout()
    residuals = fit_residuals(params, pc, xy, shrink)
    lr_model = fit_lr_calibration(params, pc, xy) if use_lr else None

    preds = []
    for pair, d in test.groupby("pair", sort=False):
        # gap-fill and advect within each period (incl. the hour either side), never across periods
        d = wf.model_inputs(d, pair, params, by="period_start")
        m = wf.PairModel(pair, params, pc, xy)
        p = m.predict(d, lidar=pair == "T03->T07")
        if pair in own:  # power from the pair's own parameters; LiDAR (and its calibration) from the shared ones
            p["downstream_power_kW"] = wf.PairModel(pair, own[pair], pc, xy).predict(d)["downstream_power_kW"]
        if pair in residuals:
            up = d["adv_upstream_power_kW"] if "adv_upstream_power_kW" in d else d.upstream_power_kW
            p["downstream_power_kW"] = rs.apply(residuals[pair], d, p.downstream_power_kW, up, pair, shrink)
        if pair == "T03->T07" and lr_model is not None:
            p = rs.apply_lr(lr_model, d, p)
        if use_scale and pair in POWER_SCALE:
            p["downstream_power_kW"] = (p["downstream_power_kW"] * POWER_SCALE[pair]).clip(0, wf.RATED_KW)
        if pair in scale_pair:
            p["downstream_power_kW"] = (p["downstream_power_kW"] * scale_pair[pair]).clip(0, wf.RATED_KW)
        if pair != "T03->T07":
            p[wf.LOS_COLS] = 0.0
        p["pair"] = pair
        p["in_period"] = d.in_period
        preds.append(p)
    pred = pd.concat(preds)
    pred = pred[pred.in_period]

    sample = pd.read_csv(wf.DATA / "sample_submission.csv")
    ts = pd.to_datetime(sample.timestamp_utc, utc=True)
    key = pd.MultiIndex.from_arrays([ts, sample.pair])
    pred = pred.set_index("pair", append=True)
    pred.index = pred.index.set_names(["timestamp_utc", "pair"])
    pred = pred.reindex(key)
    sub = sample.copy()
    for c in ["downstream_power_kW", *wf.LOS_COLS]:
        sub[c] = pred[c].to_numpy()
    assert np.isfinite(sub[["downstream_power_kW", *wf.LOS_COLS]].to_numpy()).all(), "non-finite prediction"
    validate_submission(sub)
    sub.to_csv(out, index=False, lineterminator="\n")
    print(sub.groupby("pair")[["downstream_power_kW", *wf.LOS_COLS]].mean().round(2))
    print("wrote", out.name, sub.shape)


if __name__ == "__main__":
    main()
