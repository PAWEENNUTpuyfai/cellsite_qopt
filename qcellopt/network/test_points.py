"""จุดทดสอบ (test point / ผู้ใช้ตัวแทน) ที่ใช้ตรวจเงื่อนไข SINR

boresight : จุดบนแนวลำคลื่นหลักของแต่ละ sector (เหมือนโค้ดต้นแบบ) — จำนวนเงื่อนไขน้อย เหมาะกับควอนตัม
random    : สุ่มจุดในพื้นที่ แล้วให้ sector ที่สัญญาณแรงสุดเป็นผู้ให้บริการ
file      : อ่านจากไฟล์ csv (คอลัมน์ x_m, y_m และ serving_sector ถ้ามี) เช่น ตำแหน่ง UE จาก ns-3
"""
import numpy as np
import pandas as pd

from ..config import resolve_path
from ..utils import Registry

TEST_POINT_MODES = Registry("network.test_points.mode")


def place_test_points(net, tcfg, seed=0):
    rng = np.random.default_rng(seed + 1)
    pts, owner = TEST_POINT_MODES.get_or_raise(tcfg.get("mode", "boresight"))(net, tcfg, rng)
    net.test_points = np.asarray(pts, float).reshape(-1, 2)
    net.tp_owner = np.asarray(owner, int)
    net.tp_height_m = float(tcfg.get("height_m", 1.5))
    return net


@TEST_POINT_MODES.register("boresight")
def boresight(net, tc, rng):
    d = tc.get("distance_m") or tc.get("distance_frac", 0.4) * net.typical_isd()
    m = int(tc.get("per_sector", 1))
    offs = np.linspace(-tc.get("spread_deg", 30.0), tc.get("spread_deg", 30.0), m) if m > 1 else [0.0]
    pts, owner = [], []
    for s in net.sectors:
        for o in offs:
            a = np.radians(s.azimuth_deg + o)
            pts.append((s.x + d * np.sin(a), s.y + d * np.cos(a)))
            owner.append(s.idx)
    return pts, owner


@TEST_POINT_MODES.register("random")
def random_points(net, tc, rng):
    xy = net.site_xy()
    margin = tc.get("margin_frac", 0.5) * net.typical_isd()
    lo, hi = xy.min(0) - margin, xy.max(0) + margin
    U = int(tc.get("n_random", 20))
    return rng.uniform(lo, hi, (U, 2)), -np.ones(U, int)


@TEST_POINT_MODES.register("file")
def file_points(net, tc, rng):
    df = pd.read_csv(resolve_path(tc["file"]))
    owner = df["serving_sector"].to_numpy(int) if "serving_sector" in df else -np.ones(len(df), int)
    return df[["x_m", "y_m"]].to_numpy(float), owner
