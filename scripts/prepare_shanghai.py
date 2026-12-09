"""แปลงชุดข้อมูล Shanghai Telecom (แถวละ 1 session) -> ตารางเสา (แถวละ 1 สถานี) ที่ cellsite_qopt อ่านได้

    python scripts/prepare_shanghai.py                                   # ใช้ ../dataset-telecom/data_6.1~6.30_.csv
    python scripts/prepare_shanghai.py "../data_6.1~6.15.xlsx" "../data_6.16~6.30.xlsx"
    python scripts/prepare_shanghai.py ../data_*.xlsx -o data/shanghai_sites_all.csv

ผลลัพธ์ (ค่าตั้งต้น data/shanghai_sites.csv): site_id, latitude, longitude, n_sessions, n_users, busy_hour
ไฟล์ต้นฉบับไม่มี azimuth / sector / ความสูง -> ใช้ network.file.defaults ใน YAML แทน (1 สถานี = 1 sector รอบทิศ)
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def read_sessions(path):
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xls"):
        print(f"อ่าน {path.name} (Excel ใหญ่ อาจใช้เวลาหลายนาที)...", flush=True)
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]
    df = df.loc[:, [c for c in df.columns if not c.startswith("Unnamed")]]
    if "latitude" not in df:   # csv เก็บพิกัดเป็น "lat/lon" ในคอลัมน์เดียว
        loc = df["location(latitude/lontitude)"].astype(str).str.split("/", expand=True)
        df["latitude"], df["longitude"] = loc[0], loc[1]
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    df["start time"] = pd.to_datetime(df["start time"], dayfirst=True, errors="coerce")
    return df.dropna(subset=["latitude", "longitude"])[["latitude", "longitude", "start time", "user id"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="*", default=[str(ROOT.parent / "dataset-telecom" / "data_6.1~6.30_.csv")])
    ap.add_argument("-o", "--out", default=str(ROOT / "data" / "shanghai_sites.csv"))
    args = ap.parse_args()

    df = pd.concat([read_sessions(p) for p in args.inputs], ignore_index=True)
    # พิกัดในชุดนี้ละเอียด 6 ตำแหน่ง (~0.1 m) -> ใช้พิกัดเป็นรหัสสถานี
    df = df[(df.latitude.between(30, 32.5)) & (df.longitude.between(120, 123))]   # ตัดพิกัดเสียนอกเซี่ยงไฮ้
    df["hour"] = df["start time"].dt.hour
    g = df.groupby(["latitude", "longitude"])
    sites = pd.DataFrame({
        "n_sessions": g.size(),
        "n_users": g["user id"].nunique(),
        "busy_hour": g["hour"].agg(lambda h: h.mode().iloc[0] if h.notna().any() else -1),
    }).reset_index()
    sites = sites.sort_values("n_sessions", ascending=False).reset_index(drop=True)
    sites.insert(0, "site_id", [f"SH{i:04d}" for i in range(len(sites))])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    sites.to_csv(args.out, index=False)
    print(f"{len(df):,} sessions -> {len(sites):,} สถานี  บันทึกที่ {args.out}")
    print(sites.head(10).to_string(index=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
