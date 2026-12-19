"""Residual correction on top of FLORIS, per pair, validated leave-one-month-out.

The target is the scored error itself, (measured - FLORIS) / upstream power, so the correction minimises the
metric. Features describe the inflow only (no yaw), so the response to wake steering stays FLORIS's.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from hot_open.wake_model_challenge.scoring import PAIRS_BY_NAME
from sklearn.ensemble import HistGradientBoostingRegressor

FEATURES = ["ws", "wd_rel", "ti", "up_kw"]


def features(x: pd.DataFrame, pair: str) -> pd.DataFrame:
    """x: model inputs (with adv_ columns if advected)."""
    pre = "adv_" if "adv_upstream_power_kW" in x else ""
    wd = x[pre + "upstream_consensus_wind_direction_deg"]
    return pd.DataFrame(
        {
            "ws": x[pre + "upstream_nacelle_wind_speed_ms"],
            "wd_rel": (wd - PAIRS_BY_NAME[pair].bearing_deg + 180) % 360 - 180,
            "ti": x[pre + "upstream_nacelle_ti"].clip(0.02, 0.3),
            "up_kw": x[pre + "upstream_power_kW"],
        },
        index=x.index,
    )


def make_model(**kw) -> HistGradientBoostingRegressor:
    p = dict(max_iter=150, learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=300, l2_regularization=1.0)
    p.update(kw)
    return HistGradientBoostingRegressor(**p)


def fit(x: pd.DataFrame, pred_kw: pd.Series, truth: pd.DataFrame, pair: str, **kw):
    y = ((truth.downstream_power_kW - pred_kw) / truth.upstream_power_kW).clip(-1, 1)
    m = make_model(**kw)
    m.fit(features(x, pair), y)
    return m


def apply(m, x: pd.DataFrame, pred_kw: pd.Series, up_kw: pd.Series, pair: str, shrink: float = 1.0) -> pd.Series:
    corr = m.predict(features(x, pair))
    return (pred_kw + shrink * corr * up_kw).clip(0, 2300)


# ----------------------------------------------------------------------------- LiDAR L-R calibration
LR_FEATURES = ["fl", "wd_rel", "yaw"]


def lr_features(x: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    """FLORIS's own L-R (%), and the LiDAR-advected direction and T03 yaw. x: model inputs with lid_ columns."""
    from hot_open.wake_model_challenge.scoring import left_minus_right_pct

    left, right = pred["zxtm_126m_left_los_ms"], pred["zxtm_126m_right_los_ms"]
    pre = "lid_" if "lid_upstream_power_kW" in x else ""
    wd = x[pre + "upstream_consensus_wind_direction_deg"]
    return pd.DataFrame(
        {
            "fl": left_minus_right_pct(left=left, right=right),
            "wd_rel": (wd - PAIRS_BY_NAME["T03->T07"].bearing_deg + 180) % 360 - 180,
            "yaw": x[pre + "upstream_yaw_misalignment_deg"].fillna(0.0),
        },
        index=x.index,
    )


def fit_lr(x: pd.DataFrame, pred: pd.DataFrame, truth: pd.DataFrame):
    """Map FLORIS L-R (+ direction, yaw) to measured minute L-R, on minutes with both beams measured."""
    from hot_open.wake_model_challenge.scoring import left_minus_right_pct

    ok = truth["zxtm_126m_left_los_ms"].notna() & truth["zxtm_126m_right_los_ms"].notna()
    y = left_minus_right_pct(left=truth["zxtm_126m_left_los_ms"], right=truth["zxtm_126m_right_los_ms"])
    m = make_model(max_iter=200, min_samples_leaf=200)
    m.fit(lr_features(x, pred)[ok], y[ok].clip(-150, 150))
    return m


def apply_lr(m, x: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    """Keep FLORIS's mean LOS, replace its L-R with the calibrated one."""
    out = pred.copy()
    left, right = "zxtm_126m_left_los_ms", "zxtm_126m_right_los_ms"
    mean = (pred[left] + pred[right]) / 2
    lr = np.clip(m.predict(lr_features(x, pred)), -190, 190)
    out[left], out[right] = mean * (1 + lr / 200), mean * (1 - lr / 200)
    return out
