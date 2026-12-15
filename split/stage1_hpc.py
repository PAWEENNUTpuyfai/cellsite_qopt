"""ขั้น 1 (รันบน HPC): ns-3 -> โจทย์ -> classical -> QUBO -> (ไม่บังคับ) train พารามิเตอร์ควอนตัมบนเครื่องจำลอง

    python split/stage1_hpc.py --from-stage0 results/split/<job> -c split/configs/hpc.yaml       # HPC ไม่มี ns-3
    python split/stage1_hpc.py --from-stage0 <job dir> -c split/configs/hpc.yaml --quantum off
    python split/stage1_hpc.py -c <โจทย์>.yaml -c split/configs/hpc_ns3.yaml -c split/configs/hpc.yaml   # HPC มี ns-3

ทำเหมือนขั้น 1-6 และ 8 ของ run.py ทุกอย่าง (ใช้ฟังก์ชันชุดเดียวกันใน qcellopt/) แต่ไม่ติดต่อ IBM เลย
ผล -> <job dir>/stage1_hpc/  (results.json, summary.csv, report.xlsx/md, ns3/, ... และ bundle.pkl)
คัดลอก bundle.pkl (หรือทั้งโฟลเดอร์ stage1_hpc) ไปเครื่องที่ส่งงาน IBM แล้วรัน split/stage2_ibm.py

--quantum sim (ค่าตั้งต้น) : train γ, β ตาม quantum.train (numpy/statevector/aer) แล้ว sample บนเครื่องจำลอง
                             -> พารามิเตอร์เก็บใน bundle.pkl ขั้น 2 ไม่ต้อง train ซ้ำ (ส่วนที่กินเวลาอยู่บน HPC)
--quantum off               : ข้ามควอนตัมทั้งหมด (ขั้น 2 จะ train บนเครื่องที่ส่งงาน IBM เอง)
"""
import argparse
import copy

import common  # noqa: F401  (ตั้ง sys.path ให้ import qcellopt ได้)
from pathlib import Path

from common import (BUNDLE_NAME, NS3_BUNDLE_NAME, STAGE0, STAGE1, apply_stage1_overrides, find_file, job_dir_of,
                    load_bundle, load_cfg, new_job_dir, quantum_fingerprint, save_bundle, utf8_stdout, write_json)

import numpy as np
import pandas as pd

from qcellopt.channel import compute_channel
from qcellopt.classical import BASELINES, run_baseline
from qcellopt.config import dump_config
from qcellopt.encoding import build_qubo
from qcellopt.experiments.pipeline import _measured_vs_model, _run_quantum, _run_validation, summary_table
from qcellopt.network import build_network
from qcellopt.problem import build_problem
from qcellopt.utils import MissingDependency, NotConfigured, Timer, to_jsonable

SIM_BACKENDS = ("numpy", "statevector", "aer")


def log(*a):
    print(*a, flush=True)


def run_stage1(cfg, job_dir, quantum="sim", sim_backend="numpy", validate=True, stage0=None):
    """คืน (res, bundle) และเขียนไฟล์ทั้งหมดลง job_dir/stage1_hpc

    stage0 : dict จาก ns3_bundle.pkl (ขั้น 0) -> ใช้ net (เสา + gain + noise จาก ns-3) ที่คำนวณไว้แล้ว ไม่เรียก ns-3 ที่นี่
    """
    run_dir = job_dir / STAGE1
    run_dir.mkdir(parents=True, exist_ok=True)
    timer = Timer()
    res = dict(name=cfg["experiment"]["name"], run_dir=str(run_dir), stage="stage1_hpc", skipped={})
    seed = int(cfg["experiment"]["seed"])
    rng = np.random.default_rng(seed)
    dump_config(cfg, run_dir / "config_resolved.yaml")

    # 1-3 network / channel (ns-3) / problem ----------------------------------
    if stage0 is not None:
        net = stage0["net"]
        res["stage0"] = dict(timing_s=stage0.get("timing_s"))
        log(f"[stage0] ใช้เสา + gain + noise จากขั้น 0 ({net.meta.get('channel_model')}) — ไม่เรียก ns-3 ที่นี่")
    else:
        with timer("1.network"):
            net = build_network(cfg)
        with timer("2.channel"):
            compute_channel(cfg, net, run_dir)
    with timer("3.problem"):
        problem = build_problem(cfg, net)
    res["channel"] = dict(model=net.meta.get("channel_model", cfg["channel"]["model"]),
                          ns3_los_fraction=net.meta.get("ns3_los_fraction"))
    for k in ("channel", "noise"):
        if net.meta.get(f"{k}_fallback"):
            res["skipped"][k] = net.meta[f"{k}_fallback"]
            log(f"[{k}] {net.meta[f'{k}_fallback']}")
    net.table().to_csv(run_dir / "sectors.csv", index=False)
    pd.DataFrame(10 * np.log10(net.gain), columns=[f"sector{j}" for j in range(net.n_sectors)]
                 ).assign(serving=net.serving, x_m=net.test_points[:, 0], y_m=net.test_points[:, 1]
                          ).to_csv(run_dir / "gain_db.csv", index_label="ue_id")
    if net.tp_info is not None:
        res["measured_vs_model"] = _measured_vs_model(net, problem, run_dir)
    res["problem"] = dict(n_sectors=problem.n_sectors, n_levels=problem.n_levels, n_test_points=problem.n_ues,
                          levels_w=problem.levels_w, sinr_target_db=cfg["problem"]["sinr_target_db"],
                          noise_dbm=10 * np.log10(problem.noise_w * 1000), noise_source=problem.meta["noise_source"],
                          ns3_noise=net.meta.get("ns3_noise"), objective=problem.meta["objective"],
                          search_space=problem.n_levels ** problem.n_sectors)
    log(f"[channel] model = {res['channel']['model']}, noise = {res['problem']['noise_dbm']:.2f} dBm "
        f"({res['problem']['noise_source']})")
    log(f"[network] {problem.n_sectors} sectors, {problem.n_ues} test points, {problem.n_levels} levels")

    # 4 classical (โจทย์จริง) -------------------------------------------------
    ccfg = cfg["classical"]
    methods = ccfg.get("methods") or []
    sols, ctx = {}, {}
    for m in methods:
        if BASELINES.get_or_raise(m).needs_qubo:
            continue
        with timer(f"4.classical.{m}"):
            sols[m] = run_baseline(m, problem, ccfg, ctx)
        log(f"[classical] {m:12s} cost={sols[m].cost} feasible={sols[m].feasible} t={sols[m].time_s:.3f}s")
    ref = next((sols[m] for m in ("brute_force", "milp") if m in sols and sols[m].feasible), None)
    ref_cost = ref.cost if ref else None
    ctx["reference_cost"] = ref_cost
    res["reference"] = dict(method=ref.method if ref else None, cost=ref_cost, choice=ref.choice if ref else None)

    # 5 QUBO + 6 classical บน QUBO --------------------------------------------
    ecfg = cfg["encoding"]
    with timer("5.qubo.build"):
        qubo, enc, qinfo = build_qubo(problem, ecfg)
    ctx.update(qubo=qubo, encoding=enc)
    if qubo.n <= int(ecfg.get("verify_max_qubits", 22)):
        with timer("5.qubo.verify"):
            x_star, _, allv = qubo.exact_minimum(max_qubits=qubo.n)
            c_star = enc.decode(x_star)
            qinfo["ground_state_choice"] = None if c_star is None else c_star.tolist()
            qinfo["ground_state_feasible"] = bool(c_star is not None and problem.feasible(c_star)[0])
            qinfo["ground_state_matches_optimum"] = bool(
                c_star is not None and ref_cost is not None and qinfo["ground_state_feasible"]
                and problem.cost(c_star)[0] <= ref_cost + 1e-6)
            if ref is not None:
                v_ref = qubo.value(np.concatenate([enc.encode(ref.choice),
                                                   np.zeros(qubo.n - enc.n_qubits, np.int8)]))
                qinfo["optimum_rank_in_qubo"] = int((allv < v_ref - 1e-9).sum())
    res["qubo"] = qinfo
    log(f"[qubo] {enc.name}/{qinfo['constraint_method']}: {qubo.n} qubits, "
        f"ground state = optimum? {qinfo.get('ground_state_matches_optimum', 'not checked')}")
    for m in methods:
        if BASELINES.get_or_raise(m).needs_qubo:
            with timer(f"6.classical.{m}"):
                sols[m] = run_baseline(m, problem, ccfg, ctx)
            log(f"[classical] {m:12s} cost={sols[m].cost} feasible={sols[m].feasible} t={sols[m].time_s:.3f}s")
    res["classical"] = {m: s.__dict__ for m, s in sols.items()}

    # 7 quantum บนเครื่องจำลองเท่านั้น (ไม่ติดต่อ IBM) ---------------------------
    res["quantum"] = {}
    qcfg = copy.deepcopy(cfg["quantum"])
    if quantum == "sim" and qcfg.get("enabled", True):
        if qcfg["train"].get("backend") not in SIM_BACKENDS:
            raise SystemExit(f"quantum.train.backend = {qcfg['train'].get('backend')} — ขั้น 1 train ได้เฉพาะ {SIM_BACKENDS}")
        if qcfg["sample"].get("backend") not in SIM_BACKENDS:
            qcfg["sample"]["backend"] = sim_backend
        if qcfg["sample"].get("fallback") not in SIM_BACKENDS:
            qcfg["sample"]["fallback"] = "numpy"
        if str((qcfg.get("resources") or {}).get("target")) == "ibm":   # ไม่มีการเชื่อมต่อ IBM บน HPC
            qcfg["resources"]["target"] = "basis"
        try:
            _run_quantum(cfg, qcfg, qubo, enc, problem, ref_cost, rng, seed, timer, res, True)
        except (MissingDependency, NotConfigured, ValueError) as e:
            res["skipped"]["quantum"] = str(e)
            log(f"[quantum] ข้าม: {e}")
    else:
        res["skipped"]["quantum"] = "stage1 --quantum off (train ในขั้น 2)"

    # 8 ตรวจด้วย ns-3 (classical + ควอนตัมจากเครื่องจำลอง) -----------------------
    cache = {"lte": {}}
    if validate:
        _run_validation(cfg, net, problem, sols, ref, res, run_dir, timer, True, cache)
    else:
        res["validation"] = {}
        res["skipped"]["validation"] = "stage1 --no-validate"

    # 9 บันทึก ---------------------------------------------------------------
    res["timing_s"] = timer.records
    bundle = dict(cfg=cfg, net=net, problem=problem, sols=sols, ref_method=ref.method if ref else None,
                  res=to_jsonable(res), gain_compare=cache.get("gain_compare"),
                  # Path -> str: bundle ต้องเปิดได้ทั้ง Linux (HPC) และ Windows (WindowsPath/PosixPath unpickle ข้ามระบบไม่ได้)
                  lte_done={k: (str(v[0]),) + tuple(v[1:]) for k, v in cache.get("lte", {}).items()},
                  quantum_params={k: np.asarray(o["params"]) for k, o in res["quantum"].items()},
                  quantum_fingerprint=quantum_fingerprint(cfg))
    save_bundle(bundle, run_dir / BUNDLE_NAME)
    write_json(res, run_dir / "results.json")
    summary_table(res).to_csv(run_dir / "summary.csv", index=False)
    finish_outputs(cfg, net, problem, sols, res, run_dir)
    log(f"[saved] {run_dir}")
    log(f"[next ] คัดลอก {run_dir / BUNDLE_NAME} ไปเครื่องที่ส่งงาน IBM แล้วรัน\n"
        f"        python split/stage2_ibm.py {job_dir}")
    return res, bundle


def finish_outputs(cfg, net, problem, sols, res, run_dir):
    """รูป + report.xlsx/md (ไม่ให้ส่วนนี้ทำให้ทั้งขั้นล้ม)"""
    if cfg["experiment"].get("save_plots", True):
        try:
            from qcellopt.experiments.viz import plot_network
            plot_network(net, problem, sols, run_dir / "network.png")
        except Exception as e:
            res["skipped"]["plot"] = repr(e)
    try:
        from qcellopt.experiments.report import write_report
        write_report(cfg, net, problem, to_jsonable(res), run_dir)
    except Exception as e:
        res["skipped"]["report"] = repr(e)
        log(f"[report] ข้าม: {e!r}")


if __name__ == "__main__":
    utf8_stdout()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-c", "--config", action="append", default=[],
                    help="ไฟล์ YAML (ใส่ได้หลายไฟล์ ซ้อนตามลำดับ เช่น config โจทย์ แล้วตามด้วย split/configs/hpc.yaml)")
    ap.add_argument("--set", action="append", default=[], help="แก้ค่าแบบ key.sub=value")
    ap.add_argument("-o", "--out", default=None, help="โฟลเดอร์งาน (ไม่ใส่ = results/split/<name>_<เวลา>)")
    ap.add_argument("--quantum", choices=["sim", "off"], default="sim",
                    help="sim = train + sample บนเครื่องจำลอง (ค่าตั้งต้น) | off = ข้าม")
    ap.add_argument("--sim-backend", choices=list(SIM_BACKENDS), default="numpy",
                    help="ใช้ sample แทนเมื่อ config ตั้ง quantum.sample.backend = ibm")
    ap.add_argument("--no-validate", action="store_true", help="ไม่ตรวจคำตอบด้วย ns-3 LTE")
    ap.add_argument("--from-stage0", default=None, metavar="JOB",
                    help="ใช้ผลขั้น 0 (โฟลเดอร์งาน / stage0_ns3 / ns3_bundle.pkl) -> ไม่ต้องมี ns-3 บนเครื่องนี้ "
                         "(config ตั้งต้น = ของขั้น 0, -c/--set แก้ network/channel/seed ไม่ได้, ไม่ตรวจด้วย ns-3)")
    a = ap.parse_args()
    if a.from_stage0:
        p0 = find_file(a.from_stage0, NS3_BUNDLE_NAME, STAGE0)
        s0 = load_bundle(p0)
        cfg = apply_stage1_overrides(s0["cfg"], a.config, a.set)
        job = Path(a.out) if a.out else job_dir_of(p0, STAGE0)
        job.mkdir(parents=True, exist_ok=True)
        if not a.no_validate:
            print("[stage1] --from-stage0: ข้ามการตรวจด้วย ns-3 (ทำในขั้น 3 ด้วย --validate บนเครื่องที่มี ns-3)")
        run_stage1(cfg, job, a.quantum, a.sim_backend, validate=False, stage0=s0)
    else:
        cfg = load_cfg(a.config, a.set)
        run_stage1(cfg, new_job_dir(cfg, a.out), a.quantum, a.sim_backend, not a.no_validate)
