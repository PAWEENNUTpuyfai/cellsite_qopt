"""รันหลายการทดลองแบบตาราง (grid) เพื่อเทียบ encoding / ansatz / mixer / p / penalty ฯลฯ

    python sweep.py -c configs/sweep_encodings.yaml

ในไฟล์ config ใส่
    sweep:
      grid:                         # ทุกการจับคู่ของค่าในลิสต์
        encoding.name: [one_hot, unary, binary]
        quantum.ansatz.qaoa.mixer: [x, xy_ring]
      variants:                     # (ไม่บังคับ) ชุดค่าที่ตั้งพร้อมกันหลายตัว — จับคู่ทุกกลุ่ม × grid
        input:                      # ชื่อกลุ่ม -> คอลัมน์ในตารางผล
          synthetic: {network.random.layout: hex}
          vienna: {config: configs/examples/vienna_measured.yaml}   # config = รวมไฟล์ YAML ทั้งไฟล์
        ansatz:
          qaoa_x: {quantum.ansatz.name: qaoa, quantum.ansatz.qaoa.mixer: x}
          hea: {quantum.ansatz.name: hea}
      seeds: [1, 2, 3]              # (ไม่บังคับ) ทำซ้ำหลาย seed = หลายเครือข่ายสุ่ม
      classical_once: true          # (ค่าตั้งต้น true) network/channel/classical ระดับโจทย์จริง (brute_force, milp,
                                    # max_power, greedy) รันครั้งเดียวต่อ network+seed แล้วใช้ซ้ำในคอมโบ encoding/mixer อื่น
                                    # ตาราง sweep_summary มีแถว classical เหล่านี้ครั้งเดียว ; sa_qubo/quantum รันทุกคอมโบ
ผลรวม: results/<name>_sweep_<เวลา>/sweep_summary.csv
"""
import argparse
import copy
import datetime as dt
import itertools
import sys

import pandas as pd

import yaml

from qcellopt.config import deep_update, load_config, resolve_path, set_dotted
from qcellopt.classical import BASELINES
from qcellopt.experiments import safe_run, summary_table

def apply_variant(cfg, overrides):
    """ตั้งค่าของ variant หนึ่ง: key config = รวมไฟล์ YAML, key อื่นเป็น dotted key"""
    ov = dict(overrides or {})
    if "config" in ov:
        with open(resolve_path(ov.pop("config")), encoding="utf-8") as f:
            deep_update(cfg, yaml.safe_load(f) or {})
    for k, v in ov.items():
        set_dotted(cfg, k, copy.deepcopy(v))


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
    variants = sw.get("variants") or {}
    vkeys = list(variants)
    vcombos = list(itertools.product(*(list(g.items()) for g in variants.values()))) or [()]
    keys = vkeys + list(grid)
    rows = []
    combos = list(itertools.product(*grid.values())) or [()]
    runs = list(itertools.product(seeds, vcombos, combos))
    shared = {} if sw.get("classical_once", True) else None
    for n_run, (seed, vcombo, combo) in enumerate(runs):
        cfg = copy.deepcopy(base)
        for _, ov in vcombo:
            apply_variant(cfg, ov)
        cfg["experiment"]["seed"] = seed
        cfg["experiment"]["save_plots"] = sw.get("save_plots", False)
        for k, v in zip(grid, combo):
            set_dotted(cfg, k, v)
        tag = {**{g: name for g, (name, _) in zip(vkeys, vcombo)}, **dict(zip(grid, combo)), "seed": seed}
        print(f"\n=== [{n_run + 1}/{len(runs)}] {tag}")
        res = safe_run(cfg, root / f"run{n_run:03d}", verbose=sw.get("verbose", False), shared=shared)
        if "error" in res:
            print("   ข้าม:", res["error"])
            rows.append({**tag, "error": res["error"]})
            continue
        if res.get("skipped", {}).get("quantum"):
            print("   ข้ามส่วนควอนตัม:", res["skipped"]["quantum"])
        q = res.get("qubo", {})
        reused = res.get("reused_from")
        if reused:
            print("   ใช้ network/channel/classical ซ้ำจาก", reused)
        for _, r in summary_table(res).iterrows():
            if reused and r["kind"] == "classical" and not BASELINES.get_or_raise(r["method"]).needs_qubo:
                continue   # แถวนี้มีแล้วจากการรันแรก (ค่าเท่ากันทุกตัว)
            rows.append({**tag, **r.to_dict(), "encoding": cfg["encoding"].get("name"),
                         "mixer": (cfg["quantum"]["ansatz"].get("qaoa") or {}).get("mixer"),
                         "qubits_per_sector": q.get("qubits_per_sector"), "qubo_qubits": q.get("n_qubits"),
                         "qubo_ground_ok": q.get("ground_state_matches_optimum"),
                         "qubo_build_s": res["timing_s"].get("5.qubo.build"),
                         "skipped": "; ".join(f"{k}: {v}" for k, v in res.get("skipped", {}).items())})
    root.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(root / "sweep_summary.csv", index=False)
    cols = [c for c in keys + ["qubits_per_sector", "seed", "method", "cost", "gap_to_opt", "p_optimal", "p_feasible", "n_qubits", "depth", "n_2q", "error"] if c in df]
    print(df[df.get("kind", pd.Series(dtype=str)).eq("quantum") | df.get("error", pd.Series(dtype=object)).notna()][cols].to_string(index=False))
    print(f"\n[saved] {root / 'sweep_summary.csv'}")
