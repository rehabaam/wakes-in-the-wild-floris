"""Extract a lean 10-minute SCADA table for the challenge turbines from an open-dataset year zip.

Usage: python ext_scada.py ext/2025.zip ext/scada_2025.parquet
Keeps power (tblSCTurGrid) and wind speed / yaw (tblSCTurbine) for T03, T04, T07, T08, T11, T14.
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import pandas as pd

import wakes_floris as wf

TURBINES = ["T03", "T04", "T07", "T08", "T11", "T14"]
TURBINE_COLS = ["TimeStamp", "StationId", "wtc_AcWindSp_mean", "wtc_AcWindSp_stddev", "wtc_YawPos_mean"]
GRID_COLS = ["TimeStamp", "StationId", "wtc_ActPower_mean", "wtc_ActPower_min"]


def main(zip_path: Path, out_path: Path) -> None:
    meta = pd.read_csv(wf.DATA / "Hill_of_Towie_turbine_metadata.csv")
    ids = dict(zip(meta["Station ID"], meta["Turbine Name"], strict=True))
    keep = {k for k, v in ids.items() if v in TURBINES}
    frames = []
    with zipfile.ZipFile(zip_path) as z:
        months = sorted({n.rsplit("_", 1)[-1] for n in z.namelist() if n.startswith("tblSCTurbine_")})
        for m in months:
            parts = []
            for table, cols in (("tblSCTurbine", TURBINE_COLS), ("tblSCTurGrid", GRID_COLS)):
                name = next(n for n in z.namelist() if n.startswith(f"{table}_") and n.endswith(m))
                with z.open(name) as f:
                    d = pd.read_csv(f, usecols=cols, parse_dates=["TimeStamp"])
                parts.append(d[d.StationId.isin(keep)].set_index(["TimeStamp", "StationId"]))
            month = parts[0].join(parts[1], how="outer")
            frames.append(month)
            print(m, len(month), flush=True)
    df = pd.concat(frames).reset_index()
    df["turbine"] = df.StationId.map(ids)
    df.drop(columns="StationId").to_parquet(out_path)
    print("wrote", out_path, df.shape)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
