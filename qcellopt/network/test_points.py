"""จุดทดสอบ (test point / ผู้ใช้ตัวแทน) ที่ใช้ตรวจเงื่อนไข SINR

boresight : จุดบนแนวลำคลื่นหลักของแต่ละ sector (เหมือนโค้ดต้นแบบ) — จำนวนเงื่อนไขน้อย เหมาะกับควอนตัม
random    : สุ่มจุดในพื้นที่ แล้วให้ sector ที่สัญญาณแรงสุดเป็นผู้ให้บริการ
file      : อ่านจากไฟล์ (x/y หรือ lat/lon) เช่น ตำแหน่ง UE จาก ns-3 หรือข้อมูลวัดจริงของ Vienna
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
    """จุดทดสอบจากไฟล์ (csv/xlsx/parquet/json) เช่น ตำแหน่ง UE จาก ns-3 หรือข้อมูลวัดจริง (Vienna phone/scanner)

    ตั้งค่าใน network.test_points:
      file, format          : path และรูปแบบไฟล์ (auto ดูจากนามสกุล)
      coords                : xy (เมตร, กรอบเดียวกับเสา) | latlon (แปลงด้วยจุดอ้างอิงเดียวกับเสา)
      columns               : map ชื่อคอลัมน์ {x, y, lat, lon, site_id, sector_id, serving_sector}
      filters               : เช่น {operator: A, channel_number: 1700}
      max_dist_m            : ตัดจุดที่ห่างจาก sector ที่ให้บริการเกินนี้
      per_sector            : จำนวนจุดต่อ sector (null = ใช้ทุกจุด — ระวัง: 1 จุด = 1 เงื่อนไข SINR)
      pick, pick_column     : random | worst | best (เรียงตาม pick_column เช่น sinr_db)
      drop_unserved         : true = ตัดจุดที่ sector ให้บริการไม่อยู่ในโจทย์ (ค่าตั้งต้น true เมื่อจับคู่ด้วยรหัส)
    """
    from .sites import _id_str, _read_table, latlon_to_xy

    path = resolve_path(tc["file"])
    df = _read_table(path, tc.get("format", "auto"))
    for col, val in (tc.get("filters") or {}).items():
        df = df[df[col].isin(val if isinstance(val, list) else [val])]
    cols = {**FILE_COLUMNS, **(tc.get("columns") or {})}

    if tc.get("coords", "xy") == "latlon":
        ref = net.meta.get("ref_latlon")
        if ref is None:
            raise ValueError("test_points.coords = latlon ต้องใช้คู่กับเสาที่นำเข้าแบบ latlon (network.file.coords: latlon)")
        df = df.dropna(subset=[cols["lat"], cols["lon"]])
        x, y = latlon_to_xy(df[cols["lat"]].astype(float), df[cols["lon"]].astype(float), ref)
    else:
        x, y = df[cols["x"]].to_numpy(float), df[cols["y"]].to_numpy(float)
    df = df.assign(_x=np.asarray(x, float), _y=np.asarray(y, float))

    # sector ที่ให้บริการ: จับคู่ (site_id, sector_id) กับเสาในโจทย์ > คอลัมน์ serving_sector (ลำดับ 0..n-1) > เลือกตัวแรงสุด
    if cols["site_id"] in df and cols["sector_id"] in df:
        key = {(s.site_id, s.sector_id): s.idx for s in net.sectors}
        owner = [key.get((_id_str(a), _id_str(b)), -1) for a, b in zip(df[cols["site_id"]], df[cols["sector_id"]])]
        df = df.assign(_owner=np.asarray(owner, int))
        if tc.get("drop_unserved", True):
            df = df[df._owner >= 0]
    elif cols["serving_sector"] in df:
        df = df.assign(_owner=df[cols["serving_sector"]].astype(int))
    else:
        df = df.assign(_owner=-1)

    if tc.get("max_dist_m") and (df._owner >= 0).any():
        sxy = net.sector_xy()
        own = df._owner.to_numpy()
        d = np.where(own >= 0, np.hypot(df._x - sxy[own.clip(0), 0], df._y - sxy[own.clip(0), 1]), 0.0)
        df = df[d <= float(tc["max_dist_m"])]

    m = tc.get("per_sector")
    if m:
        pick, pcol = tc.get("pick", "random"), tc.get("pick_column", "sinr_db")
        if pick == "random":
            df = df.sample(frac=1.0, random_state=int(rng.integers(2**31)))
        elif pick in ("worst", "best"):
            df = df.dropna(subset=[pcol]).sort_values(pcol, ascending=(pick == "worst"), kind="stable")
        else:
            raise ValueError(f"test_points.pick ไม่รู้จัก: {pick} (random | worst | best)")
        df = df.groupby("_owner", sort=True, group_keys=False).head(int(m)).sort_values("_owner", kind="stable")

    if df.empty:
        raise ValueError(f"ไม่เหลือจุดทดสอบหลังกรอง {path.name} — ตรวจ filters / max_dist_m / เสาที่เลือก")
    # เก็บค่าที่วัดได้ไว้เทียบกับแบบจำลองภายหลัง (pipeline บันทึกเป็น test_points.csv)
    keep = [c for c in (cols["lat"], cols["lon"], *MEASURED_COLUMNS) if c in df]
    net.tp_info = df[keep].reset_index(drop=True)
    return df[["_x", "_y"]].to_numpy(float), df._owner.to_numpy(int)


FILE_COLUMNS = dict(x="x_m", y="y_m", lat="latitude", lon="longitude",
                    site_id="enb_id", sector_id="sector_id", serving_sector="serving_sector")
MEASURED_COLUMNS = ("time", "rsrp_dbm", "rsrq_db", "sinr_db", "cinr_db", "pathloss_db", "dl_throughput_mbps",
                    "channel_number", "pci")
