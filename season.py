"""Seasonal check of the FLORIS model on the open dataset's 10-minute SCADA.

Wind direction comes from the upstream turbine's yaw position, re-northed per pair and month so that the wake dip
sits where the model's direction offset puts it. Errors are as in the challenge metric, on 10-minute means.
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from hot_open.wake_model_challenge.scoring import PAIRS_BY_NAME
from scipy.optimize import curve_fit

import predict
import wakes_floris as wf

PAIRS = ["T03->T07", "T11->T14", "T07->T04", "T07->T08"]


def pair_frame(scada: pd.DataFrame, pair: str) -> pd.DataFrame:
    tp = PAIRS_BY_NAME[pair]
    w = scada.pivot_table(index="TimeStamp", columns="turbine")
    u, d = tp.upstream, tp.downstream
    df = pd.DataFrame(
        {
            "P_u": w["wtc_ActPower_mean"][u],
            "P_d": w["wtc_ActPower_mean"][d],
            "Pmin_u": w["wtc_ActPower_min"][u],
            "Pmin_d": w["wtc_ActPower_min"][d],
            "ws": w["wtc_AcWindSp_mean"][u],
            "ti": w["wtc_AcWindSp_stddev"][u] / w["wtc_AcWindSp_mean"][u],
            "yaw": w["wtc_YawPos_mean"][u],
        }
    )
    ok = df.Pmin_u.gt(0) & df.Pmin_d.gt(0) & df.P_u.between(250, 2250, inclusive="left") & df.notna().all(axis=1)
    df = df[ok].copy()
    df["rel"] = (df.yaw - tp.bearing_deg + 180) % 360 - 180
    return df


def dip_centre(df: pd.DataFrame) -> float:
    """Direction (relative to bearing) of the deepest wake, from a Gaussian-dip fit of the power ratio."""
    x = df[df.rel.abs() < 45]
    b = x.groupby(np.round(x.rel)).apply(lambda g: g.P_d.sum() / g.P_u.sum())

    def f(t, a, depth, c, s):
        return a - depth * np.exp(-0.5 * ((t - c) / s) ** 2)

    p, _ = curve_fit(f, b.index.to_numpy(float), b.to_numpy(), p0=[1.0, 0.3, 0.0, 8.0], maxfev=20000)
    return float(p[2]), float(p[1])


def run(scada_path: Path, params: wf.Params):
    scada = pd.read_parquet(scada_path)
    pc, xy = wf.empirical_power_curve(), wf.layout()
    out = {}
    for pair in PAIRS:
        tp = PAIRS_BY_NAME[pair]
        df = pair_frame(scada, pair)
        off = params.wd_offset[pair]
        parts = []
        c_year, d_year = dip_centre(df)
        print(f"{pair}: whole-year dip at {c_year:+.1f} deg from bearing, depth {d_year:.2f}", flush=True)
        for month, g in df.groupby(df.index.month):
            c, depth = c_year, np.nan
            if (g.rel.abs() < 30).sum() >= 300:
                try:
                    c_m, depth = dip_centre(g)
                    c = c_m if abs(c_m - c_year) < 10 else c_year
                except (RuntimeError, ValueError):
                    pass
            g = g.assign(wd=(g.yaw - c - off) % 360, dip_c=c, dip_depth=depth)
            parts.append(g)
        df = pd.concat(parts)
        df = df[((df.wd - tp.bearing_deg + 180) % 360 - 180).abs() < 15]
        x = pd.DataFrame(
            {
                "upstream_nacelle_wind_speed_ms": df.ws,
                "upstream_consensus_wind_direction_deg": df.wd,
                "upstream_nacelle_ti": df.ti,
                "upstream_yaw_misalignment_deg": 0.0,
                "upstream_power_kW": df.P_u,
            },
            index=df.index,
        )
        p = wf.PairModel(pair, params, pc, xy).predict(x)
        df["err"] = ((p.downstream_power_kW - df.P_d) / df.P_u).clip(-1, 1)
        out[pair] = df
    return out


if __name__ == "__main__":
    params = dataclasses.replace(predict.load_params(Path("tuned_params.json")), adv_factor=None)
    res = run(Path(sys.argv[1] if len(sys.argv) > 1 else "ext/scada_2025.parquet"), params)
    night = lambda ix: (ix.hour >= 20) | (ix.hour < 8)  # noqa: E731
    for pair, df in res.items():
        g = df.groupby(df.index.month)
        t = pd.DataFrame(
            {
                "n": g.size(),
                "bias": g.err.mean(),
                "rmse": g.err.apply(lambda e: np.sqrt((e**2).mean())),
                "bias_night": df[night(df.index)].groupby(df[night(df.index)].index.month).err.mean(),
                "dip_c": g.dip_c.first(),
                "dip_depth": g.dip_depth.first(),
                "ti": g.ti.median(),
            }
        ).round(3)
        print(f"== {pair}\n{t.to_string()}")
