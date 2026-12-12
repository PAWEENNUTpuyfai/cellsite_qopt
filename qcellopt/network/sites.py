"""สถานีฐาน (site) และ sector: สร้างแบบสุ่ม หรือ นำเข้าจากไฟล์ (csv / xlsx / parquet / json)

ข้อตกลงพิกัด: x = ทิศตะวันออก (m), y = ทิศเหนือ (m)
azimuth แบบภูมิศาสตร์: 0° = เหนือ, 90° = ตะวันออก (หมุนตามเข็มนาฬิกา) เหมือนข้อมูลเสาจริง
"""
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from ..config import resolve_path
from ..utils import Registry

SITE_SOURCES = Registry("network.source")
EARTH_R = 6_371_000.0

# ชื่อคอลัมน์มาตรฐาน -> ชื่อคอลัมน์ในไฟล์ (เปลี่ยนได้ใน network.file.columns)
DEFAULT_COLUMNS = dict(site_id="site_id", sector_id="sector_id", name="name", x="x_m", y="y_m",
                       lat="latitude", lon="longitude", height="height_m",
                       azimuth="azimuth_deg", tilt="tilt_deg")


@dataclass
class Sector:
    idx: int            # ลำดับ sector ในโจทย์ (0..n-1) = ลำดับตัวแปรใน QUBO
    site_id: str
    name: str
    x: float
    y: float
    height_m: float
    azimuth_deg: float
    tilt_deg: float = 0.0
    sector_id: str = ""  # รหัส sector เดิมในไฟล์ (ใช้จับคู่กับข้อมูลวัด เช่น enb_id + sector_id)


@dataclass
class Network:
    sectors: list
    meta: dict = field(default_factory=dict)
    test_points: np.ndarray = None   # (U, 2) จุดทดสอบ/ผู้ใช้ตัวแทน (m)
    tp_owner: np.ndarray = None      # (U,) sector เจ้าของจุด (-1 = ให้เลือก sector ที่แรงสุด)
    tp_height_m: float = 1.5
    serving: np.ndarray = None       # (U,) sector ที่ให้บริการจุด u
    gain: np.ndarray = None          # (U, n) channel gain เชิงเส้นจาก sector j ไปยังจุด u
    tp_info: pd.DataFrame = None     # (U แถว) ข้อมูลเดิมของจุดทดสอบจากไฟล์ (lat/lon, ค่าที่วัดได้)

    @property
    def n_sectors(self):
        return len(self.sectors)

    @property
    def site_ids(self):
        return list(dict.fromkeys(s.site_id for s in self.sectors))

    def sector_xy(self):
        return np.array([[s.x, s.y] for s in self.sectors], float)

    def site_xy(self):
        first = {}
        for s in self.sectors:
            first.setdefault(s.site_id, (s.x, s.y))
        return np.array(list(first.values()), float)

    def table(self):
        return pd.DataFrame([asdict(s) for s in self.sectors])

    def typical_isd(self):
        """ระยะห่างระหว่างสถานีโดยประมาณ (median ของระยะถึงสถานีที่ใกล้ที่สุด)"""
        xy = self.site_xy()
        if len(xy) < 2:
            return float(self.meta.get("isd_m", 500.0))
        D = np.hypot(*(xy[:, None, :] - xy[None, :, :]).transpose(2, 0, 1))
        np.fill_diagonal(D, np.inf)
        return float(np.median(D.min(1)))


def build_sites(cfg):
    ncfg = cfg["network"]
    src = ncfg["source"]
    sectors, meta = SITE_SOURCES.get_or_raise(src)(ncfg.get(src) or {}, seed=cfg["experiment"]["seed"])
    if not sectors:
        raise ValueError("ไม่มี sector หลังจากสร้าง/กรองข้อมูล ตรวจ network.* ใน config")
    return Network(sectors=sectors, meta={"source": src, **meta})


# ---------------------------------------------------------------- แบบสุ่ม
def _hex_positions(n, isd):
    """ตำแหน่งแบบรังผึ้ง: สถานีกลาง แล้ววนวงแหวนออกไป"""
    dirs = [(1, 0), (1, -1), (0, -1), (-1, 0), (-1, 1), (0, 1)]
    axial, ring = [(0, 0)], 1
    while len(axial) < n:
        q, r = -ring, ring
        for d in dirs:
            for _ in range(ring):
                axial.append((q, r))
                q, r = q + d[0], r + d[1]
        ring += 1
    qr = np.array(axial[:n], float)
    return np.c_[isd * (qr[:, 0] + qr[:, 1] / 2), isd * np.sqrt(3) / 2 * qr[:, 1]]


def _uniform_positions(n, area, min_dist, rng, max_tries=10000):
    pts = []
    for _ in range(max_tries):
        p = rng.uniform(0, area, 2)
        if all(np.hypot(*(p - q)) >= min_dist for q in pts):
            pts.append(p)
            if len(pts) == n:
                return np.array(pts)
    raise ValueError("วางสถานีแบบ uniform ไม่ได้ ลอง area_m ใหญ่ขึ้นหรือ min_site_dist_m เล็กลง")


@SITE_SOURCES.register("random")
def random_sites(rc, seed=0):
    rng = np.random.default_rng(seed)
    n, S, isd = int(rc["n_sites"]), int(rc["sectors_per_site"]), float(rc["isd_m"])
    layout = rc.get("layout", "hex")
    if layout == "hex":
        pos = _hex_positions(n, isd)
    elif layout == "line":
        pos = np.c_[np.arange(n) * isd, np.zeros(n)]
    elif layout == "uniform":
        pos = _uniform_positions(n, float(rc["area_m"]), float(rc["min_site_dist_m"]), rng)
    else:
        raise ValueError(f"network.random.layout = {layout} ไม่รู้จัก (hex | line | uniform)")
    sectors = []
    for s, (x, y) in enumerate(pos):
        rot = rng.uniform(0, 360) if rc.get("random_site_rotation", False) else 0.0
        for k in range(S):
            az = rc.get("azimuth_offset_deg", 0.0) + rot + 360.0 * k / S
            az += rng.uniform(-1, 1) * rc.get("azimuth_jitter_deg", 0.0)
            sectors.append(Sector(len(sectors), f"S{s}", f"S{s}-{k}", float(x), float(y),
                                  float(rc.get("height_m", 25.0)), float(az % 360),
                                  float(rc.get("tilt_deg", 0.0))))
    return sectors, {"isd_m": isd, "layout": layout}


# ---------------------------------------------------------------- นำเข้าจากไฟล์
def _read_table(path, fmt):
    fmt = (path.suffix.lower().lstrip(".") if fmt in (None, "auto") else fmt)
    if fmt == "csv":
        return pd.read_csv(path)
    if fmt in ("xlsx", "xls"):
        return pd.read_excel(path)   # ต้องมี openpyxl
    if fmt == "parquet":
        return pd.read_parquet(path)
    if fmt == "json":
        return pd.read_json(path)
    raise ValueError(f"ไม่รองรับรูปแบบไฟล์ {fmt}")


@SITE_SOURCES.register("file")
def file_sites(fc, seed=0):
    path = resolve_path(fc["path"])
    df = _read_table(path, fc.get("format", "auto"))
    for col, val in (fc.get("filters") or {}).items():
        df = df[df[col].isin(val if isinstance(val, list) else [val])]
    cols = {**DEFAULT_COLUMNS, **(fc.get("columns") or {})}
    dflt = fc.get("defaults") or {}
    sel = fc.get("select") or {}
    center = sel.get("center")

    if fc.get("coords", "xy") == "latlon":
        lat = df[cols["lat"]].astype(float).to_numpy()
        lon = df[cols["lon"]].astype(float).to_numpy()
        ref = tuple(map(float, center)) if center else (float(lat.mean()), float(lon.mean()))  # center = [lat, lon]
        x, y = latlon_to_xy(lat, lon, ref)
        cxy = (0.0, 0.0)
    else:
        ref = None
        x = df[cols["x"]].astype(float).to_numpy()
        y = df[cols["y"]].astype(float).to_numpy()
        cxy = tuple(center) if center else (x.mean(), y.mean())    # center = [x, y]
    df = df.assign(_x=x, _y=y, _d=np.hypot(x - cxy[0], y - cxy[1])).sort_values("_d", kind="stable")

    if cols["site_id"] in df:
        df = df.assign(_site=df[cols["site_id"]].map(_id_str))
    else:   # ไม่มีรหัสสถานี: ถือว่าพิกัดเดียวกัน (ปัด 1 m) = สถานีเดียวกัน
        df = df.assign(_site=[f"{a:.0f}_{b:.0f}" for a, b in zip(df._x, df._y)])
    if sel.get("radius_m"):
        df = df[df._d <= float(sel["radius_m"])]
    tol = sel.get("dedupe_azimuth_deg")
    if tol and cols["azimuth"] in df:   # ข้อมูลจริงมักมีหลาย cell (หลาย carrier) ในทิศเดียวกัน -> เก็บไว้ตัวเดียว
        keep, seen = [], {}
        for ix, site, az in zip(df.index, df._site, df[cols["azimuth"]].astype(float)):
            if all(abs((az - a + 180) % 360 - 180) > float(tol) for a in seen.get(site, [])):
                keep.append(ix)
                seen.setdefault(site, []).append(az)
        df = df.loc[keep]
    if sel.get("max_sites"):
        keep = list(dict.fromkeys(df._site))[: int(sel["max_sites"])]
        df = df[df._site.isin(keep)]
    if sel.get("max_sectors"):
        df = df.head(int(sel["max_sectors"]))

    def col(row, key, default):
        c = cols.get(key)
        return row[c] if c in row and pd.notna(row[c]) else default

    sectors = []
    for _, r in df.iterrows():
        sec = col(r, "sector_id", len(sectors))
        sectors.append(Sector(
            len(sectors), str(r._site), str(col(r, "name", f"{r._site}-{sec}")),
            float(r._x), float(r._y),
            float(col(r, "height", dflt.get("height_m", 25.0))),
            float(col(r, "azimuth", dflt.get("azimuth_deg", 0.0))) % 360,
            float(col(r, "tilt", dflt.get("tilt_deg", 0.0))),
            _id_str(sec)))
    meta = {"path": str(path), "n_rows_used": len(df)}
    if ref is not None:   # จุดอ้างอิงของการแปลง lat/lon -> x/y (จุดทดสอบจากไฟล์ lat/lon ต้องใช้จุดเดียวกัน)
        meta["ref_latlon"] = list(ref)
    return sectors, meta


def _id_str(v):
    """รหัสเป็นข้อความเดียวกันไม่ว่าอ่านมาเป็น int / float / str (12, 12.0, "12" -> "12")"""
    try:
        f = float(v)
        return str(int(f)) if f.is_integer() else str(v)
    except (TypeError, ValueError):
        return str(v)


def latlon_to_xy(lat, lon, ref):
    """แปลง lat/lon -> x/y (m) แบบ equirectangular รอบจุดอ้างอิง ref = (lat0, lon0)"""
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    return (EARTH_R * np.radians(lon - ref[1]) * np.cos(np.radians(ref[0])),
            EARTH_R * np.radians(lat - ref[0]))
