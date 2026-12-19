"""Write submission.csv from the tuned FLORIS baseline. Usage: python predict.py [params.json]"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from hot_open.wake_model_challenge.scoring import validate_submission

import wakes_floris as wf

ROOT = Path(__file__).parent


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
    )


def main() -> None:
    params = load_params(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "tuned_params.json")
    test = pd.read_parquet(wf.DATA / "test.parquet")
    # fill gaps within each period (incl. the hour either side), never across periods
    test = wf.fill_within_period(test, by="period_start")
    pc, xy = wf.empirical_power_curve(), wf.layout()

    preds = []
    for pair, d in test.groupby("pair", sort=False):
        m = wf.PairModel(pair, params, pc, xy)
        p = m.predict(d, lidar=pair == "T03->T07")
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
    sub.to_csv(ROOT / "submission.csv", index=False, lineterminator="\n")
    print(sub.groupby("pair")[["downstream_power_kW", *wf.LOS_COLS]].mean().round(2))
    print("wrote submission.csv", sub.shape)


if __name__ == "__main__":
    main()
