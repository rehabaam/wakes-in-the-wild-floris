"""FLORIS baseline for the Kaggle "Wakes in the Wild: Hill of Towie" challenge.

Approach
--------
* One two-turbine FLORIS model (GCH: Gauss velocity + Gauss deflection) per pair, laid out from the
  turbine metadata with hot-open's own projection.
* SWT-2.3-VS-82 power curve fitted from the training data (upstream power vs nacelle wind speed);
  thrust coefficient from Cp via a scale factor (tuned).
* Each minute is run with the upstream turbine's nacelle wind speed, turbulence intensity and yaw
  misalignment (sign flipped for FLORIS), and its consensus wind direction plus a per-pair offset.
  Minute-scale wind-direction uncertainty is integrated with Gauss-Hermite quadrature.
* Downstream power = measured upstream power x FLORIS (P_down / P_up). The ratio cancels
  anemometer-calibration and air-density drift, and the metric is normalised by upstream power.
* ZXTM Left/Right LOS for T03->T07: FLORIS streamwise velocity sampled at the 126 m, 59 m probe points
  of the LiDAR on T07 (T07 assumed facing the wind), projected on the beams with hot-open's geometry.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from floris import FlorisModel
from hot_open.wake_model_challenge import zxtm
from hot_open.wake_model_challenge.layout import turbine_xy
from hot_open.wake_model_challenge.scoring import PAIRS_BY_NAME, scored_minutes

DATA = Path(__file__).parent / "data"
D_ROTOR = 82.0
HUB = 59.0
RATED_KW = 2300.0
LOS_COLS = ["zxtm_126m_left_los_ms", "zxtm_126m_right_los_ms"]
TRAIN_FILES = {"T03->T07": "train_T03_T07", "T11->T14": "train_T11_T14", "T07->T04": "train_T07_T04"}


# ----------------------------------------------------------------------------- parameters
@dataclass
class Params:
    wd_offset: dict[str, float] = field(
        default_factory=lambda: {"T03->T07": 0.0, "T11->T14": 0.0, "T07->T08": 0.0, "T07->T04": 0.0}
    )
    wd_std: float = 4.0  # deg, minute-scale direction uncertainty
    ct_scale: float = 1.9  # Ct = min(ct_scale * Cp, ct_max)
    ct_max: float = 0.85
    vel_ka: float = 0.38  # Gauss wake expansion: k = ka * TI + kb
    vel_kb: float = 0.004
    defl_scale: float = 1.0  # multiplies Gauss deflection ka (deflection strength proxy)
    ti_min: float = 0.04
    ti_max: float = 0.25
    shear: float = 0.12
    n_quad: int = 5
    lidar_wd_std: float = 4.0  # deg, direction uncertainty used for the LiDAR probes only
    lr_gain: float = 1.0  # scales predicted (L - R) about (L + R) / 2; 1 = pure FLORIS
    adv_factor: float | None = None  # wake advection speed / wind speed; None = no travel-time delay
    adv_sigma: float = 0.7  # minutes, smoothing around the travel-time delay
    adv_inputs: bool = True  # also advect the FLORIS inputs (else only the power multiplier)


# ----------------------------------------------------------------------------- turbine
def empirical_power_curve() -> pd.DataFrame:
    """Median upstream power per 0.5 m/s nacelle wind-speed bin, normal minutes, |yaw| < 4 deg."""
    frames = [pd.read_parquet(DATA / f"{f}.parquet") for f in TRAIN_FILES.values()]
    d = pd.concat(frames)
    d = d[d.upstream_normal & d.upstream_yaw_misalignment_deg.abs().lt(4)]
    edges = np.arange(2.0, 20.5, 0.5)
    b = pd.cut(d.upstream_nacelle_wind_speed_ms, edges)
    pc = d.groupby(b, observed=True).upstream_power_kW.median()
    ws = np.array([iv.mid for iv in pc.index])
    p = np.maximum.accumulate(pc.to_numpy())  # monotone
    return pd.DataFrame({"ws": ws, "power": np.minimum(p, RATED_KW)})


def turbine_dict(pc: pd.DataFrame, params: Params) -> dict:
    ws = np.concatenate([[0.0, 2.0, 2.5], pc.ws.to_numpy(), [20.5, 25.0, 25.01, 50.0]])
    pw = np.concatenate([[0.0, 0.0, 0.0], pc.power.to_numpy(), [RATED_KW, RATED_KW, 0.0, 0.0]])
    area = np.pi * (D_ROTOR / 2) ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        cp = np.where(ws > 0, pw * 1e3 / (0.5 * 1.225 * area * ws**3), 0.0)
    ct = np.clip(params.ct_scale * cp, 0.0, params.ct_max)
    ct[(ws < 2.5) | (ws > 25.0)] = 0.0
    ct = np.maximum(ct, 0.0001)
    return {
        "turbine_type": "SWT-2.3-VS-82",
        "hub_height": HUB,
        "rotor_diameter": D_ROTOR,
        "TSR": 8.0,
        "operation_model": "cosine-loss",
        "power_thrust_table": {
            "ref_air_density": 1.225,
            "ref_tilt": 6.0,
            "cosine_loss_exponent_yaw": 1.88,
            "cosine_loss_exponent_tilt": 1.88,
            "wind_speed": ws.tolist(),
            "power": pw.tolist(),
            "thrust_coefficient": ct.tolist(),
        },
    }


def layout() -> pd.DataFrame:
    meta = pd.read_csv(DATA / "Hill_of_Towie_turbine_metadata.csv").rename(columns={"Turbine Name": "Name"})
    return turbine_xy(meta)


# ----------------------------------------------------------------------------- model
class PairModel:
    def __init__(self, pair: str, params: Params, pc: pd.DataFrame, xy: pd.DataFrame):
        self.pair, self.params = pair, params
        tp = PAIRS_BY_NAME[pair]
        self.up, self.down = tp.upstream, tp.downstream
        cfg = FlorisModel.get_defaults()
        cfg["flow_field"]["wind_shear"] = params.shear
        cfg["wake"]["wake_velocity_parameters"]["gauss"]["ka"] = params.vel_ka
        cfg["wake"]["wake_velocity_parameters"]["gauss"]["kb"] = params.vel_kb
        cfg["wake"]["wake_deflection_parameters"]["gauss"]["ka"] = 0.38 * params.defl_scale
        cfg["logging"]["console"]["level"] = "ERROR"
        x = xy.loc[[self.up, self.down], "x"].to_numpy()
        y = xy.loc[[self.up, self.down], "y"].to_numpy()
        cfg["farm"] = {"layout_x": x.tolist(), "layout_y": y.tolist(), "turbine_type": [turbine_dict(pc, params)]}
        cfg["flow_field"]["wind_directions"] = [270.0]
        cfg["flow_field"]["wind_speeds"] = [8.0]
        cfg["flow_field"]["turbulence_intensities"] = [0.06]
        self.fm = FlorisModel(cfg)
        self.down_xy = (float(x[1]), float(y[1]))

    def _inputs(self, df: pd.DataFrame, pre: str = "adv_") -> pd.DataFrame:
        p = self.params
        pre = pre if (p.adv_inputs and f"{pre}upstream_power_kW" in df) else ""
        ws = df[pre + "upstream_nacelle_wind_speed_ms"].clip(3.0, 24.0).fillna(8.0)
        wd = df[pre + "upstream_consensus_wind_direction_deg"].fillna(PAIRS_BY_NAME[self.pair].bearing_deg)
        ti = df[pre + "upstream_nacelle_ti"].clip(p.ti_min, p.ti_max).fillna(0.08)
        yaw = df[pre + "upstream_yaw_misalignment_deg"].fillna(0.0).clip(-30, 30)
        return pd.DataFrame({"ws": ws, "wd": wd, "ti": ti, "yaw": yaw}, index=df.index)

    def predict(self, df: pd.DataFrame, lidar: bool = False, chunk: int = 20000) -> pd.DataFrame:
        inp = self._inputs(df)
        if lidar:
            lid = self._inputs(df, pre="lid_").add_prefix("l_")
            inp = inp.join(lid)
        outs = [self._predict_chunk(inp.iloc[i : i + chunk], lidar) for i in range(0, len(inp), chunk)]
        out = pd.concat(outs)
        up = df["adv_upstream_power_kW"] if "adv_upstream_power_kW" in df else df.upstream_power_kW
        ratio = out.pop("ratio")
        model_down = out.pop("p_down")
        out["downstream_power_kW"] = np.where(up.gt(50), up * ratio, model_down).clip(0, RATED_KW)
        return out

    def _predict_chunk(self, inp: pd.DataFrame, lidar: bool) -> pd.DataFrame:
        p = self.params
        n = len(inp)
        nodes, weights = np.polynomial.hermite.hermgauss(p.n_quad)
        dwd = nodes * np.sqrt(2) * p.wd_std
        w = weights / np.sqrt(np.pi)
        k = len(dwd)
        wd_c = inp.wd.to_numpy() + p.wd_offset.get(self.pair, 0.0)
        wd = (np.repeat(wd_c, k) + np.tile(dwd, n)) % 360
        ws = np.repeat(inp.ws.to_numpy(), k)
        ti = np.repeat(inp.ti.to_numpy(), k)
        yaw = np.zeros((n * k, 2))
        yaw[:, 0] = -np.repeat(inp.yaw.to_numpy(), k)  # FLORIS yaw is positive counter-clockwise
        self.fm.set(wind_directions=wd, wind_speeds=ws, turbulence_intensities=ti, yaw_angles=yaw)
        self.fm.run()
        pw = self.fm.get_turbine_powers().reshape(n, k, 2) / 1e3
        p_up = (pw[:, :, 0] * w).sum(1)
        p_down = (pw[:, :, 1] * w).sum(1)
        out = pd.DataFrame({"ratio": p_down / np.maximum(p_up, 1e-6), "p_down": p_down}, index=inp.index)
        if lidar:
            # separate run: the LiDAR samples a fixed point for ~10 s a minute, so it sees less
            # direction smearing than the rotor-averaged power does
            dwd_l = nodes * np.sqrt(2) * p.lidar_wd_std
            wdl_c = inp.l_wd.to_numpy() + p.wd_offset.get(self.pair, 0.0)
            wd_l = (np.repeat(wdl_c, k) + np.tile(dwd_l, n)) % 360
            yaw_l = np.zeros((n * k, 2))
            yaw_l[:, 0] = -np.repeat(inp.l_yaw.to_numpy(), k)
            self.fm.set(
                wind_directions=wd_l,
                wind_speeds=np.repeat(inp.l_ws.to_numpy(), k),
                turbulence_intensities=np.repeat(inp.l_ti.to_numpy(), k),
                yaw_angles=yaw_l,
            )
            self.fm.run()
            los = self._los(inp.assign(wd=inp.l_wd), wd_l, n, k, w)
            mean, half = los.mean(1), (los[:, 0] - los[:, 1]) / 2
            half = np.clip(p.lr_gain * half, -0.95 * mean, 0.95 * mean)
            out[LOS_COLS] = np.column_stack([mean + half, mean - half])
        return out

    def _los(self, inp, wd_samples, n, k, w) -> np.ndarray:
        """Left/right LOS at 126 m, 59 m. T07 faces the (unshifted) wind direction, binned to 1 deg."""
        sel = [(126.0, 59.0, "Left"), (126.0, 59.0, "Right")]
        yaw_bins = np.round(inp.wd.to_numpy()) % 360
        uniq = np.unique(yaw_bins)
        pts = pd.concat(
            [
                zxtm.probe_points(rotor_x=self.down_xy[0], rotor_y=self.down_xy[1], yaw_pos_deg=float(b)).loc[sel]
                for b in uniq
            ],
            keys=uniq,
        )
        u = self.fm.sample_flow_at_points(pts.x.to_numpy(), pts.y.to_numpy(), pts.z.to_numpy())  # (n*k, npts)
        col = np.searchsorted(uniq, yaw_bins)  # per row
        res = np.empty((n, 2))
        for s in range(2):
            idx = np.repeat(col * 2 + s, k)
            u_s = u[np.arange(n * k), idx]
            bx = pts.beam_x.to_numpy()[idx]
            by = pts.beam_y.to_numpy()[idx]
            wr = np.deg2rad(wd_samples)
            los = np.abs(u_s * (-np.sin(wr) * bx - np.cos(wr) * by))
            res[:, s] = (los.reshape(n, k) * w).sum(1)
        return res


# ----------------------------------------------------------------------------- data helpers
def load_train(pair: str) -> pd.DataFrame:
    d = pd.read_parquet(DATA / f"{TRAIN_FILES[pair]}.parquet")
    for c in LOS_COLS:
        if c not in d:
            d[c] = np.nan
    return d


def fill_within_period(df: pd.DataFrame, by: str | None = None) -> pd.DataFrame:
    cols = [
        "upstream_nacelle_wind_speed_ms",
        "upstream_consensus_wind_direction_deg",
        "upstream_nacelle_ti",
        "upstream_power_kW",
    ]
    out = df.copy()
    if by is None:
        out[cols] = out[cols].ffill().bfill()
    else:
        out[cols] = out.groupby(by)[cols].transform(lambda s: s.ffill().bfill())
    out["upstream_yaw_misalignment_deg"] = out["upstream_yaw_misalignment_deg"].fillna(0.0)
    return out


def scored_subset(pair: str) -> pd.DataFrame:
    d = load_train(pair)
    return d[scored_minutes(d)["power"]]


def model_inputs(df: pd.DataFrame, pair: str, params: Params, by: str | None = None) -> pd.DataFrame:
    """Gap-filled (and, if params.adv_factor is set, travel-time advected) inputs for a contiguous table."""
    out = fill_within_period(df, by=by)
    if params.adv_factor is not None:
        out = advect(out, pair, params.adv_factor, params.adv_sigma, by=by)
        if pair == "T03->T07":  # the 126 m LiDAR probes sit ~126 m short of T07
            d = pair_spacing(pair) - zxtm.LOS_RANGE_M
            out = advect(out, pair, params.adv_factor, params.adv_sigma, by=by, dist=d, prefix="lid_")
    return out


# ----------------------------------------------------------------------------- wake travel time
ADVECT_COLS = [
    "upstream_power_kW",
    "upstream_nacelle_wind_speed_ms",
    "upstream_nacelle_ti",
    "upstream_yaw_misalignment_deg",
]
MAX_LAG = 8


def advect(
    df: pd.DataFrame,
    pair: str,
    factor: float,
    sigma: float,
    by: str | None = None,
    dist: float | None = None,
    prefix: str = "adv_",
) -> pd.DataFrame:
    """Return ``df`` with ``adv_<col>`` columns: the upstream values that reach the downstream turbine now.

    The delay is spacing / (factor x wind speed) minutes, per row; values are a Gaussian-weighted mean (std
    ``sigma`` minutes) over integer lags 0..MAX_LAG around it. The wind direction is advected on the unit circle.
    Lags never cross ``by`` groups (the test periods); a missing lag falls back to the nearest available value.
    """
    if dist is None:
        dist = pair_spacing(pair)
    out = df.copy()
    wd = np.deg2rad(out["upstream_consensus_wind_direction_deg"])
    out["_s"], out["_c"] = np.sin(wd), np.cos(wd)
    cols = [*ADVECT_COLS, "_s", "_c"]
    groups = [out] if by is None else [g for _, g in out.groupby(by, sort=False)]
    res = []
    for g in groups:
        ws = g["upstream_nacelle_wind_speed_ms"].clip(2.0, 25.0).to_numpy()
        tau = dist / (factor * ws * 60.0)  # minutes
        lags = np.arange(MAX_LAG + 1)
        w = np.exp(-0.5 * ((lags[None, :] - tau[:, None]) / max(sigma, 1e-3)) ** 2)
        acc = {c: np.zeros(len(g)) for c in cols}
        wsum = {c: np.zeros(len(g)) for c in cols}
        for k in lags:
            sh = g[cols].shift(k)
            for c in cols:
                v = sh[c].to_numpy()
                ok = np.isfinite(v)
                acc[c][ok] += w[ok, k] * v[ok]
                wsum[c][ok] += w[ok, k]
        a = pd.DataFrame({c: acc[c] / np.where(wsum[c] > 0, wsum[c], np.nan) for c in cols}, index=g.index)
        a = a.fillna(g[cols])
        res.append(a)
    a = pd.concat(res).reindex(out.index)
    for c in ADVECT_COLS:
        out[f"{prefix}{c}"] = a[c]
    out[f"{prefix}upstream_consensus_wind_direction_deg"] = np.rad2deg(np.arctan2(a["_s"], a["_c"])) % 360
    return out.drop(columns=["_s", "_c"])


def pair_spacing(pair: str) -> float:
    tp = PAIRS_BY_NAME[pair]
    xy = layout()
    return float(np.hypot(*(xy.loc[tp.upstream] - xy.loc[tp.downstream]).to_numpy()))
