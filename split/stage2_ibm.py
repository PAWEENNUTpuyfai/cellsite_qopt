"""ขั้น 2 (รันบนเครื่องที่ส่งงาน IBM Quantum ได้): sample วงจร QAOA/HEA บนเครื่องควอนตัมจริง

    python split/stage2_ibm.py results/split/default_20261215-101500                 # dry run (ไม่เสียโควตา)
    python split/stage2_ibm.py results/split/default_20261215-101500 --submit        # ส่งงานจริง
    python split/stage2_ibm.py <job dir> --set quantum.backends.ibm.backend_name=ibm_torino --submit
    python split/stage2_ibm.py <job dir> --backend aer --set quantum.backends.aer.noise=fake:FakeBrisbane  # ซ้อมด้วย noise

อาร์กิวเมนต์แรก: โฟลเดอร์งาน, โฟลเดอร์ stage1_hpc หรือไฟล์ bundle.pkl จากขั้น 1 (ไม่ต้องมี ns-3 ในเครื่องนี้)
config: ของขั้น 1 (ใน bundle) -> split/configs/ibm.yaml -> -c ... -> --set ...  (แก้ได้เฉพาะ quantum.* / experiment.*)
พารามิเตอร์ γ, β: ใช้ที่ train ไว้ในขั้น 1 (ถ้า encoding/ansatz ตรงกัน) ไม่งั้น train ที่นี่ด้วย quantum.train.backend
ผล -> <job dir>/stage2_ibm/  (results.json, summary.csv, ibm_counts_p*.json, circuit_*.qasm)
     job id ถูกจำไว้ใน quantum.backends.ibm.job_cache — รันคำสั่งเดิมซ้ำจะดึงผล job เดิม ไม่ส่งใหม่
จากนั้นรวมผลด้วย split/stage3_merge.py (ตรวจคำตอบด้วย ns-3 ต้องรันขั้น 3 บน HPC พร้อม --validate)
"""
import argparse
import json
from pathlib import Path

import common  # noqa: F401
from common import (SPLIT_DIR, STAGE1, STAGE2, apply_stage2_overrides, find_bundle, load_bundle, quantum_fingerprint,
                    utf8_stdout, write_json)

import numpy as np

from qcellopt.config import dump_config
from qcellopt.encoding import build_qubo
from qcellopt.experiments.pipeline import summary_table
from qcellopt.metrics import distribution_metrics
from qcellopt.quantum import CostEvaluator, circuit_resources, make_ansatz, make_backend, train
from qcellopt.utils import MissingDependency, NotConfigured, Timer

DEFAULT_OVERLAY = SPLIT_DIR / "configs" / "ibm.yaml"


def log(*a):
    print(*a, flush=True)


def run_stage2(bundle_path, configs=(), overrides=(), out=None, retrain=False):
    bundle_path = find_bundle(bundle_path)
    b = load_bundle(bundle_path)
    cfg = apply_stage2_overrides(b["cfg"], configs, overrides)
    job_dir = bundle_path.parent.parent if bundle_path.parent.name == STAGE1 else bundle_path.parent
    run_dir = Path(out) if out else job_dir / STAGE2
    run_dir.mkdir(parents=True, exist_ok=True)
    dump_config(cfg, run_dir / "config_resolved.yaml")

    problem, ref = b["problem"], b["res"]["reference"]
    ref_cost = ref["cost"]
    seed = int(cfg["experiment"]["seed"])
    rng = np.random.default_rng(seed)
    timer = Timer()
    res = dict(name=cfg["experiment"]["name"], run_dir=str(run_dir), stage="stage2_ibm",
               stage1_bundle=str(bundle_path), skipped={}, quantum={})

    qubo, enc, qinfo = build_qubo(problem, cfg["encoding"])    # สร้างซ้ำจากโจทย์เดิม (deterministic)
    res["qubo"] = qinfo
    qcfg = cfg["quantum"]
    acfg, tcfg, scfg = qcfg["ansatz"], qcfg["train"], qcfg["sample"]
    rcfg = qcfg.get("resources") or {}
    reps = acfg.get("reps", [1])
    reps = reps if isinstance(reps, list) else [reps]

    params = b.get("quantum_params") or {}
    if retrain or b.get("quantum_fingerprint") != quantum_fingerprint(cfg):
        if params and not retrain:
            log("[stage2] encoding/ansatz ต่างจากขั้น 1 -> train ใหม่ที่นี่")
        params = {}
    need_train = [p for p in reps if f"p{p}" not in params]
    if need_train and tcfg.get("backend") == "ibm" and not (qcfg["backends"].get("ibm") or {}).get("allow_train"):
        raise SystemExit("quantum.train.backend = ibm จะส่งงานหลายร้อยครั้ง — train บน numpy/aer "
                         "หรือตั้ง quantum.backends.ibm.allow_train=true ถ้าตั้งใจ")
    log(f"[stage2] {qubo.n} qubits, p = {reps}; ใช้พารามิเตอร์จากขั้น 1: "
        f"{[p for p in reps if f'p{p}' in params] or '-'}; train ที่นี่: {need_train or '-'}")

    evaluator = CostEvaluator(qubo)
    sample_name = scfg.get("backend", "ibm")
    with timer("7.quantum.backend_setup"):
        train_be = make_backend(tcfg.get("backend", "numpy"), qcfg, qubo.n, seed) if need_train else None
        try:
            sample_be = make_backend(sample_name, qcfg, qubo.n, seed)
        except (MissingDependency, NotConfigured) as e:
            fb = scfg.get("fallback")
            if not fb:
                raise SystemExit(f"[stage2] เชื่อมต่อ {sample_name} ไม่ได้: {e}")
            res["skipped"]["sample_backend"] = f"{e} -> ใช้ {fb} แทน"
            sample_be, sample_name = make_backend(fb, qcfg, qubo.n, seed), fb
    prev = None
    try:
        for p in reps:
            key = f"p{p}"
            ansatz = make_ansatz(acfg.get("name", "qaoa"), qubo, enc, p, acfg)
            if key in params:
                theta, tinfo = np.asarray(params[key], float), {"from": "stage1"}
                st1 = (b["res"].get("quantum") or {}).get(key) or {}
                fval, tb = st1.get("train_value"), f"stage1:{st1.get('train_backend')}"
            else:
                starts = list(ansatz.warm_start_from(prev)) if tcfg.get("layerwise_warm_start", True) else []
                starts += [ansatz.initial_params(rng) for _ in range(int(tcfg.get("restarts", 5)))]
                with timer(f"7.quantum.{key}.train"):
                    theta, fval, tinfo = train(ansatz, train_be, evaluator, tcfg, starts, rng)
                tb = tcfg.get("backend", "numpy")
            prev = theta
            out = dict(reps=p, n_params=int(len(theta)), params=theta, train_value=fval, train=tinfo,
                       train_backend=tb, sample_backend=sample_name)
            try:
                shots = int(scfg.get("shots", 4096))
                with timer(f"7.quantum.{key}.sample"):
                    idx, w = sample_be.distribution(ansatz, theta, shots)
                if getattr(sample_be, "last_counts", None) is not None:
                    (run_dir / f"ibm_counts_{key}.json").write_text(json.dumps(sample_be.last_counts), encoding="utf-8")
                    out["ibm_job"] = sample_be.jobs[-1]
                    sample_be.last_counts = None
                if sample_be.exact and scfg.get("emulate_shots", True):
                    cnt = rng.multinomial(shots, w / w.sum())
                    idx, w = idx[cnt > 0], cnt[cnt > 0].astype(float)
                out["metrics"] = distribution_metrics(idx, w, qubo, enc, problem, ref_cost)
            except (MissingDependency, NotConfigured) as e:   # dry_run / job ยังไม่เสร็จ / วงจรใหญ่เกิน
                out["metrics"], out["skipped_sample"] = None, str(e)
                log(f"[stage2] {key}: {e}")
            try:
                with timer(f"7.quantum.{key}.resources"):
                    qc = ansatz.circuit(theta)
                    out["resources"] = circuit_resources(qc, rcfg, seed, pass_manager=getattr(sample_be, "pm", None))
                if rcfg.get("export_qasm", True):
                    qasm3 = __import__("qiskit.qasm3", fromlist=["dumps"])
                    (run_dir / f"circuit_{acfg.get('name', 'qaoa')}_{key}.qasm").write_text(
                        qasm3.dumps(qc.decompose(["state_preparation", "xx_plus_yy"])), encoding="utf-8")
            except (MissingDependency, NotConfigured) as e:
                out["skipped_resources"] = str(e)
            res["quantum"][key] = out
            m = out["metrics"] or {}
            r = (out.get("resources") or {}).get("transpiled") or {}
            log(f"[quantum] {sample_name} p={p}: P(opt)={m.get('p_optimal', float('nan')):.3f}  "
                f"P(feas)={m.get('p_feasible', float('nan')):.3f}  best={m.get('best_cost')}  "
                f"depth={r.get('depth')} 2q={r.get('n_2q')}")
    finally:
        for be in {id(x): x for x in (train_be, sample_be) if x is not None}.values():
            if hasattr(be, "jobs"):
                res["ibm"] = dict(backend=be.backend.name, jobs=be.jobs)
                res["ibm_job_ids"] = be.job_ids
            if hasattr(be, "close"):
                be.close()
        res["timing_s"] = timer.records
        write_json(res, run_dir / "results.json")
    summary_table(dict(res, reference=ref, classical={})).to_csv(run_dir / "summary.csv", index=False)
    log(f"[saved] {run_dir}")
    log(f"[next ] python split/stage3_merge.py {job_dir}      (บน HPC เพิ่ม --validate เพื่อตรวจด้วย ns-3)")
    return res


if __name__ == "__main__":
    utf8_stdout()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage1", help="โฟลเดอร์งาน / โฟลเดอร์ stage1_hpc / bundle.pkl")
    ap.add_argument("-c", "--config", action="append", default=[],
                    help=f"YAML เพิ่มเติม (แก้ได้เฉพาะ quantum/experiment) ต่อจาก {DEFAULT_OVERLAY.name}")
    ap.add_argument("--set", action="append", default=[], help="แก้ค่าแบบ quantum.key=value")
    ap.add_argument("--no-default-overlay", action="store_true", help=f"ไม่ใช้ {DEFAULT_OVERLAY.name}")
    ap.add_argument("--backend", default=None, help="sample backend (ค่าตั้งต้นจาก ibm.yaml = ibm) เช่น aer เพื่อซ้อม")
    ap.add_argument("--submit", action="store_true", help="ส่งงานจริง (= quantum.backends.ibm.dry_run=false)")
    ap.add_argument("--retrain", action="store_true", help="ไม่ใช้พารามิเตอร์จากขั้น 1 (train ใหม่ที่นี่)")
    ap.add_argument("-o", "--out", default=None, help="โฟลเดอร์ผล (ไม่ใส่ = <job dir>/stage2_ibm)")
    a = ap.parse_args()
    cfgs = ([] if a.no_default_overlay else [str(DEFAULT_OVERLAY)]) + a.config
    sets = list(a.set)
    if a.backend:
        sets.append(f"quantum.sample.backend={a.backend}")
        if a.backend != "ibm":
            sets.append("quantum.resources.target=basis")
    if a.submit:
        sets.append("quantum.backends.ibm.dry_run=false")
    run_stage2(a.stage1, cfgs, sets, a.out, a.retrain)
