"""รายงานสรุปของการรันหนึ่งครั้ง: report.xlsx (แยก sheet) + report.md (อ่านง่าย)

sheet / หัวข้อ
  1_inputs        ค่าที่ใช้คำนวณ (config ที่มีผล + ขนาดโจทย์)
  2_sites         สถานีฐาน / sector ที่ใช้ (x, y [, lat, lon], ความสูง, azimuth, tilt)
  3_users         ผู้ใช้ (จุดทดสอบ): ตำแหน่ง, sector ที่ให้บริการ, gain, SINR เมื่อส่งเต็มกำลัง [+ ค่าที่วัดจริง]
  4_gain_db       channel gain (dB) ผู้ใช้ × sector ที่ใช้แก้โจทย์ (จาก ns-3 หรือสูตร 3GPP)
  5_gain_ns3_cmp  gain จาก ns-3 ที่ขอมาเทียบ (เมื่อโจทย์ใช้สูตร 3GPP และเปิด ns3_gain_compare)
  6_methods       ผลของแต่ละวิธีคำนวณ: ระดับ/กำลังส่งต่อ sector, พลังงาน, ผ่าน SINR?, ตัวชี้วัดควอนตัม, ผล ns-3
  7_sinr_per_user SINR ของผู้ใช้แต่ละคนภายใต้กำลังส่งของแต่ละวิธี (ทำนาย [+ ns-3])
  8_ns3           การตั้งค่าและผลสรุปของ ns-3 (channel, LTE validation, gain compare)
  9_timing        เวลาแต่ละขั้น
  10_skipped      ขั้นที่ข้าม / ใช้ fallback
"""
from pathlib import Path

import numpy as np
import pandas as pd

from ..network.sites import EARTH_R


def _db(x):
    with np.errstate(divide="ignore"):
        return 10 * np.log10(np.asarray(x, float))


def _dbm(w):
    return None if w is None or w <= 0 else round(float(10 * np.log10(w) + 30), 2)


def _xy_to_latlon(x, y, ref):
    lat0, lon0 = ref
    return (lat0 + np.degrees(np.asarray(y) / EARTH_R),
            lon0 + np.degrees(np.asarray(x) / (EARTH_R * np.cos(np.radians(lat0)))))


def _get(cfg, dotted, default=None):
    cur = cfg
    for p in dotted.split("."):
        if not isinstance(cur, dict) or p not in cur:
            return default
        cur = cur[p]
    return cur


# ------------------------------------------------------------------ ตารางย่อย
def inputs_table(cfg, net, problem, res):
    src = _get(cfg, "network.source")
    tp_mode = _get(cfg, "network.test_points.mode")
    ans = _get(cfg, "quantum.ansatz.name")
    rows = [
        ("experiment", "name", _get(cfg, "experiment.name")),
        ("experiment", "seed", _get(cfg, "experiment.seed")),
        ("network", "source", src),
    ]
    if src == "random":
        rows += [("network", f"random.{k}", _get(cfg, f"network.random.{k}"))
                 for k in ("layout", "n_sites", "sectors_per_site", "isd_m", "height_m", "tilt_deg")]
    else:
        rows += [("network", f"file.{k}", _get(cfg, f"network.file.{k}")) for k in ("path", "coords", "filters", "select")]
    rows += [("network", "test_points.mode", tp_mode), ("network", "test_points.serving", _get(cfg, "network.test_points.serving"))]
    if tp_mode == "file":
        rows += [("network", f"test_points.{k}", _get(cfg, f"network.test_points.{k}"))
                 for k in ("file", "filters", "max_dist_m", "per_sector", "pick")]
    elif tp_mode == "random":
        rows += [("network", "test_points.n_random", _get(cfg, "network.test_points.n_random"))]
    else:
        rows += [("network", "test_points.per_sector", _get(cfg, "network.test_points.per_sector"))]
    rows += [
        ("network", "จำนวนสถานี (site)", len({s.site_id for s in net.sectors})),
        ("network", "จำนวน sector", net.n_sectors),
        ("network", "จำนวนผู้ใช้ (จุดทดสอบ)", problem.n_ues),
        ("channel", "model ที่ตั้ง", _get(cfg, "channel.model")),
        ("channel", "model ที่ใช้จริง", res["channel"]["model"]),
        ("channel", "pathloss", _get(cfg, "channel.pathloss")),
        ("channel", "frequency_ghz", _get(cfg, "channel.frequency_ghz")),
        ("channel", "ns-3 LOS fraction", res["channel"].get("ns3_los_fraction")),
        ("problem", "objective", problem.meta.get("objective")),
        ("problem", "sinr_target_db", _get(cfg, "problem.sinr_target_db")),
        ("problem", "noise_dbm", round(float(_db(problem.noise_w * 1000)), 2)),
        ("problem", "noise มาจาก", problem.meta.get("noise_source")),
        ("problem", "ระดับกำลังส่ง (dBm)", [_dbm(w) or "off" for w in problem.levels_w]),
        ("problem", "ระดับกำลังส่ง (W)", [round(float(w), 3) for w in problem.levels_w]),
        ("problem", "energy_model", _get(cfg, "problem.energy_model")),
        ("problem", "จำนวนคำตอบที่เป็นไปได้", problem.n_levels ** problem.n_sectors),
        ("encoding", "name", _get(cfg, "encoding.name")),
        ("encoding", "constraint_method", _get(cfg, "encoding.constraint_method")),
        ("encoding", "penalty", _get(cfg, f"encoding.{_get(cfg, 'encoding.constraint_method')}")),
        ("encoding", "จำนวนคิวบิต", (res.get("qubo") or {}).get("n_qubits")),
        ("encoding", "ground state = คำตอบดีที่สุด?", (res.get("qubo") or {}).get("ground_state_matches_optimum")),
        ("quantum", "enabled", _get(cfg, "quantum.enabled")),
        ("quantum", "ansatz", ans),
        ("quantum", "reps (p)", _get(cfg, "quantum.ansatz.reps")),
    ]
    if ans == "qaoa":
        rows += [("quantum", "qaoa.mixer", _get(cfg, "quantum.ansatz.qaoa.mixer"))]
    else:
        rows += [("quantum", "hea", _get(cfg, "quantum.ansatz.hea"))]
    rows += [(("quantum", f"train.{k}", _get(cfg, f"quantum.train.{k}"))) for k in ("backend", "objective", "optimizer", "maxiter", "restarts")]
    rows += [("quantum", f"sample.{k}", _get(cfg, f"quantum.sample.{k}")) for k in ("backend", "shots")]
    rows += [("validation", "ns3_lte.enabled", _get(cfg, "validation.ns3_lte.enabled")),
             ("validation", "ns3_gain_compare.enabled", _get(cfg, "validation.ns3_gain_compare.enabled"))]
    return pd.DataFrame(rows, columns=["หมวด", "ค่า", "ที่ใช้"]).assign(ที่ใช้=lambda d: d["ที่ใช้"].map(
        lambda v: v if isinstance(v, (int, float, str, bool)) or v is None else str(v)))


def sites_table(net):
    df = net.table()
    ref = net.meta.get("ref_latlon")
    if ref is not None:
        df["lat"], df["lon"] = _xy_to_latlon(df.x, df.y, ref)
    return df


def users_table(net, problem):
    U = np.arange(problem.n_ues)
    xy = net.test_points
    df = pd.DataFrame(dict(ue_id=U, x_m=xy[:, 0], y_m=xy[:, 1]))
    ref = net.meta.get("ref_latlon")
    if ref is not None:
        df["lat"], df["lon"] = _xy_to_latlon(df.x_m, df.y_m, ref)
    df["serving_sector"] = problem.serving
    df["serving_name"] = [net.sectors[j].name for j in problem.serving]
    df["dist_to_serving_m"] = np.hypot(*(xy - net.sector_xy()[problem.serving]).T)
    df["gain_serving_db"] = _db(problem.gain[U, problem.serving])
    G = problem.gain.copy()
    G[U, problem.serving] = 0
    df["strongest_interferer_db"] = _db(G.max(1))
    df["sinr_all_max_power_db"] = _db(problem.sinr(np.full(problem.n_sectors, problem.n_levels - 1))[0])
    if net.tp_info is not None:   # ค่าที่วัดได้จริงจากไฟล์
        info = net.tp_info.drop(columns=[c for c in ("latitude", "longitude") if c in net.tp_info and "lat" in df])
        df = pd.concat([df, info.add_prefix("measured_").reset_index(drop=True)], axis=1)
    return df


def gain_table(gain, net, problem):
    df = pd.DataFrame(_db(gain), columns=[f"{j}:{s.name}" for j, s in enumerate(net.sectors)])
    df.insert(0, "ue_id", np.arange(len(df)))
    df.insert(1, "serving_sector", problem.serving)
    return df


def _all_solutions(res):
    """{ชื่อวิธี: dict(kind, choice, ...)} ทั้ง classical และ quantum แต่ละ p"""
    out = {}
    for m, s in (res.get("classical") or {}).items():
        out[m] = dict(kind="classical", choice=s.get("choice"), time_s=s.get("time_s"),
                      note=(s.get("info") or {}).get("skipped") or (s.get("info") or {}).get("note"))
    for key, o in (res.get("quantum") or {}).items():
        m = o.get("metrics") or {}
        r = (o.get("resources") or {}).get("transpiled") or {}
        t = res.get("timing_s") or {}
        out[f"quantum_{key}"] = dict(
            kind="quantum", choice=m.get("best_choice"), p_optimal=m.get("p_optimal"), p_feasible=m.get("p_feasible"),
            p_valid=m.get("p_valid"), n_params=o.get("n_params"), train_value=o.get("train_value"),
            train_backend=o.get("train_backend"), sample_backend=o.get("sample_backend"),
            depth=r.get("depth"), n_2q=r.get("n_2q"),
            time_s=t.get(f"7.quantum.{key}.train", 0) + t.get(f"7.quantum.{key}.sample", 0))
    return out


def methods_table(net, problem, res):
    ref = (res.get("reference") or {}).get("cost")
    lte = ((res.get("validation") or {}).get("ns3_lte") or {}).get("methods") or {}
    rows = []
    for name, s in _all_solutions(res).items():
        row = dict(method=name, kind=s["kind"])
        c = s.get("choice")
        if c is not None:
            ev = problem.evaluate(c)
            for j, lv in enumerate(ev["choice"]):
                row[f"P_{j}:{net.sectors[j].name} (dBm)"] = _dbm(problem.levels_w[lv]) or "off"
            row.update(cost=ev["cost"], gap_to_opt=None if ref is None else ev["cost"] - ref,
                       feasible=ev["feasible"], min_sinr_db=ev["min_sinr_db"],
                       n_users_below_target=int(np.sum(np.asarray(ev["sinr_db"]) < float(_db(problem.sinr_target)) - 1e-6)),
                       sectors_off=int(np.sum(problem.levels_w[np.asarray(c)] <= 0)))
        else:
            row.update(cost=None, feasible=False, note="ไม่พบคำตอบ")
        for k in ("p_optimal", "p_feasible", "p_valid", "n_params", "train_value", "train_backend", "sample_backend",
                  "depth", "n_2q", "time_s", "note"):
            if s.get(k) is not None:
                row[k] = s[k]
        v = lte.get(name)
        if v:
            row.update(ns3_min_sinr_db=v.get("ns3_min_sinr_db"), ns3_feasible=v.get("ns3_feasible"),
                       ns3_n_below_target=v.get("n_ue_below_target"), ns3_error_db_mean=v.get("error_db_mean"))
        rows.append(row)
    return pd.DataFrame(rows)


def sinr_table(problem, res, run_dir):
    rows = []
    for name, s in _all_solutions(res).items():
        if s.get("choice") is None:
            continue
        sinr = _db(problem.sinr(np.asarray(s["choice"], int))[0])
        for u in range(problem.n_ues):
            rows.append(dict(method=name, ue_id=u, serving_sector=int(problem.serving[u]), predicted_sinr_db=float(sinr[u])))
    df = pd.DataFrame(rows)
    f = Path(run_dir) / "ns3_validation.csv"
    if f.exists() and not df.empty:
        v = pd.read_csv(f)[["method", "ue_id", "ns3_sinr_db", "ns3_rsrp_dbm"]]
        df = df.merge(v, on=["method", "ue_id"], how="left")
    if not df.empty:
        df["target_db"] = float(_db(problem.sinr_target))
        df["pass"] = df.predicted_sinr_db >= df.target_db - 1e-6
        if "ns3_sinr_db" in df:
            df["ns3_pass"] = df.ns3_sinr_db >= df.target_db - 1e-6
    return df


def ns3_table(res):
    rows = [("channel", "model ที่ใช้คำนวณ gain", res["channel"]["model"]),
            ("channel", "ns-3 LOS fraction", res["channel"].get("ns3_los_fraction"))]
    val = res.get("validation") or {}
    for k, v in ((val.get("ns3_lte") or {}).get("settings") or {}).items():
        rows.append(("ns3_lte (settings)", k, v))
    if val.get("ns3_lte"):
        rows.append(("ns3_lte", "จำนวนการจำลอง", val["ns3_lte"].get("n_simulations")))
        for m, v in val["ns3_lte"]["methods"].items():
            rows.append(("ns3_lte", f"{m}: ns-3 min SINR (dB) / ผ่าน?",
                         f"{v.get('ns3_min_sinr_db')} / {v.get('ns3_feasible')}"))
    for k, v in (val.get("ns3_gain_compare") or {}).items():
        rows.append(("ns3_gain_compare", k, v))
    for k in ("channel", "ns3_lte", "ns3_gain_compare"):
        if k in (res.get("skipped") or {}):
            rows.append(("ข้าม", k, res["skipped"][k]))
    return pd.DataFrame(rows, columns=["หมวด", "ค่า", "ผล"]).assign(ผล=lambda d: d["ผล"].map(
        lambda v: v if isinstance(v, (int, float, str, bool)) or v is None else str(v)))


# ------------------------------------------------------------------ เขียนไฟล์
def _md_table(df, floatfmt="{:.3g}", max_rows=60):
    if df is None or df.empty:
        return "_(ไม่มีข้อมูล)_\n"
    d = df.head(max_rows)

    def fmt(v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return ""
        if isinstance(v, (float, np.floating)):
            return floatfmt.format(v)
        return str(v).replace("|", "\\|").replace("\n", " ")
    lines = ["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)]
    lines += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in d.itertuples(index=False)]
    if len(df) > max_rows:
        lines.append(f"\n_(แสดง {max_rows} จาก {len(df)} แถว — ดูทั้งหมดใน report.xlsx)_")
    return "\n".join(lines) + "\n"


def write_report(cfg, net, problem, res, run_dir):
    run_dir = Path(run_dir)
    sheets = {
        "1_inputs": inputs_table(cfg, net, problem, res),
        "2_sites": sites_table(net),
        "3_users": users_table(net, problem),
        "4_gain_db": gain_table(net.gain, net, problem),
    }
    cmp_file = run_dir / "ns3" / "gain_compare" / "gain.csv"
    if cmp_file.exists():
        from ..ns3 import load_gain_csv
        sheets["5_gain_ns3_cmp"] = gain_table(load_gain_csv(cmp_file, net), net, problem)
    sheets["6_methods"] = methods_table(net, problem, res)
    sheets["7_sinr_per_user"] = sinr_table(problem, res, run_dir)
    sheets["8_ns3"] = ns3_table(res)
    sheets["9_timing"] = pd.DataFrame(sorted((res.get("timing_s") or {}).items()), columns=["ขั้น", "วินาที"])
    sheets["10_skipped"] = pd.DataFrame(sorted((res.get("skipped") or {}).items()), columns=["ขั้น", "เหตุผล"])

    files = {}
    try:
        with pd.ExcelWriter(run_dir / "report.xlsx") as xw:
            for name, df in sheets.items():
                df.to_excel(xw, sheet_name=name, index=False)
        files["xlsx"] = "report.xlsx"
    except ImportError:   # ไม่มี openpyxl: เขียนเป็น csv แยกไฟล์
        d = run_dir / "report"
        d.mkdir(exist_ok=True)
        for name, df in sheets.items():
            df.to_csv(d / f"{name}.csv", index=False)
        files["csv_dir"] = "report/"

    gsrc = res["channel"]["model"]
    ref = res.get("reference") or {}
    md = [f"# รายงานผล: {res['name']}", "",
          f"- โฟลเดอร์: `{run_dir}`",
          f"- channel gain คำนวณด้วย: **{gsrc}**" + (f" (fallback: {res['skipped']['channel']})" if "channel" in res.get("skipped", {}) else ""),
          f"- คำตอบอ้างอิง: {ref.get('method')} cost = {ref.get('cost')}",
          f"- ตารางเต็มทุกหัวข้อ: `{files.get('xlsx', files.get('csv_dir'))}`", "",
          "## 1. ค่าที่ใช้คำนวณ", _md_table(sheets["1_inputs"]),
          "## 2. สถานีฐาน / sector", _md_table(sheets["2_sites"], "{:.6g}"),
          "## 3. ผู้ใช้ (จุดทดสอบ)", _md_table(sheets["3_users"], "{:.6g}"),
          f"## 4. channel gain (dB) จาก {gsrc}", _md_table(sheets["4_gain_db"], "{:.2f}")]
    if "5_gain_ns3_cmp" in sheets:
        md += ["### gain จาก ns-3 (ขอมาเทียบ)", _md_table(sheets["5_gain_ns3_cmp"], "{:.2f}")]
    md += ["## 5. ผลของแต่ละวิธีคำนวณ", _md_table(sheets["6_methods"], "{:.4g}"),
           "## 6. SINR ของผู้ใช้แต่ละคนในแต่ละวิธี", _md_table(sheets["7_sinr_per_user"], "{:.2f}"),
           "## 7. ns-3", _md_table(sheets["8_ns3"]),
           "## 8. เวลา (วินาที)", _md_table(sheets["9_timing"]),
           "## 9. ขั้นที่ข้าม", _md_table(sheets["10_skipped"])]
    (run_dir / "report.md").write_text("\n".join(md), encoding="utf-8")
    files["md"] = "report.md"
    return files
