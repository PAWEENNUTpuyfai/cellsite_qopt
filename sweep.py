"""รันหลายการทดลองแบบตาราง (grid) เพื่อเทียบ encoding / ansatz / mixer / p / penalty ฯลฯ

    python sweep.py -c configs/sweep_encodings.yaml

ในไฟล์ config ใส่
    sweep:
      grid:                         # ทุกการจับคู่ของค่าในลิสต์
        encoding.name: [one_hot, unary, binary]
        quantum.ansatz.qaoa.mixer: [x, xy_ring]
      seeds: [1, 2, 3]              # (ไม่บังคับ) ทำซ้ำหลาย seed = หลายเครือข่ายสุ่ม
ผลรวม: results/<name>_sweep_<เวลา>/sweep_summary.csv
"""
import argparse
import copy
import datetime as dt
import itertools
import sys

import pandas as pd

from qcellopt.config import load_config, resolve_path, set_dotted
from qcellopt.experiments import safe_run, summary_table

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", required=True)
    ap.add_argument("--set", action="append", default=[])
    args = ap.parse_args()
    base = load_config(args.config, args.set)
    sw = base.get("sweep") or {}
    grid = sw.get("grid") or {}
    seeds = sw.get("seeds") or [base["experiment"]["seed"]]
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    root = resolve_path(base["experiment"].get("output_dir", "results")) / f"{base['experiment']['name']}_sweep_{stamp}"
    keys = list(grid)
    rows = []
    combos = list(itertools.product(*grid.values())) or [()]
    for n_run, (seed, combo) in enumerate(itertools.product(seeds, combos)):
        cfg = copy.deepcopy(base)
        cfg["experiment"]["seed"] = seed
        cfg["experiment"]["save_plots"] = sw.get("save_plots", False)
        for k, v in zip(keys, combo):
            set_dotted(cfg, k, v)
        tag = dict(zip(keys, combo), seed=seed)
        print(f"\n=== [{n_run + 1}/{len(seeds) * len(combos)}] {tag}")
        res = safe_run(cfg, root / f"run{n_run:03d}", verbose=sw.get("verbose", False))
        if "error" in res:
            print("   ข้าม:", res["error"])
            rows.append({**tag, "error": res["error"]})
            continue
        if res.get("skipped", {}).get("quantum"):
            print("   ข้ามส่วนควอนตัม:", res["skipped"]["quantum"])
        q = res.get("qubo", {})
        for _, r in summary_table(res).iterrows():
            rows.append({**tag, **r.to_dict(), "qubo_qubits": q.get("n_qubits"),
                         "qubo_ground_ok": q.get("ground_state_matches_optimum"),
                         "qubo_build_s": res["timing_s"].get("5.qubo.build"),
                         "skipped": "; ".join(f"{k}: {v}" for k, v in res.get("skipped", {}).items())})
    root.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(root / "sweep_summary.csv", index=False)
    cols = [c for c in keys + ["seed", "method", "cost", "gap_to_opt", "p_optimal", "p_feasible", "n_qubits", "depth", "n_2q", "error"] if c in df]
    print(df[df.get("kind", pd.Series(dtype=str)).eq("quantum") | df.get("error", pd.Series(dtype=object)).notna()][cols].to_string(index=False))
    print(f"\n[saved] {root / 'sweep_summary.csv'}")
