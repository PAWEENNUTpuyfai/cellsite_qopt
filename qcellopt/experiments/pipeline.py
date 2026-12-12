"""ลำดับการทดลองหนึ่งครั้ง (ตาม config เดียว)

1 network   : สร้าง/นำเข้าเสา + จุดทดสอบ
2 channel   : channel gain (3GPP analytic หรือ ns-3)
3 problem   : SINR + พลังงาน
4 classical : baseline ระดับโจทย์จริง (brute force / MILP / max power / greedy) -> คำตอบอ้างอิง
5 qubo      : encoding + penalty -> QUBO, ตรวจว่า ground state ของ QUBO = คำตอบอ้างอิง
6 classical : baseline ระดับ QUBO (simulated annealing)
7 quantum   : ทุกค่า p: หาพารามิเตอร์ (train backend) -> สุ่มวัด (sample backend) -> ตัวชี้วัด + นับเกต
8 validate  : ตรวจคำตอบด้วย ns-3 — จำลอง LTE ด้วยกำลังส่งที่ได้ แล้ววัด SINR จริง (+ เทียบ gain กับ ns-3)
9 บันทึกผล  : results/<name>_<เวลา>/  (report.xlsx + report.md = สรุปทุกค่าของการรันนี้ ดู report.py)
"""
import datetime as dt
import json
import traceback
from pathlib import Path

import subprocess

import numpy as np
import pandas as pd

from ..channel import compute_channel
from ..classical import BASELINES, run_baseline
from ..config import dump_config, resolve_path
from ..encoding import build_qubo
from ..metrics import distribution_metrics
from ..network import build_network
from ..problem import build_problem
from ..quantum import CostEvaluator, circuit_resources, make_ansatz, make_backend, train
from ..utils import MissingDependency, NotConfigured, Timer, to_jsonable


def _log(verbose, *a):
    if verbose:
        print(*a, flush=True)


def make_run_dir(cfg, out_dir=None):
    if out_dir is None:
        stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        out_dir = resolve_path(cfg["experiment"].get("output_dir", "results")) / f"{cfg['experiment']['name']}_{stamp}"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def _measured_vs_model(net, problem, run_dir):
    """บันทึก test_points.csv (ค่าที่วัดได้ + ค่าจากแบบจำลอง) และสรุปความต่างเฉลี่ย (แบบจำลอง − วัดจริง)

    model_coupling_loss_db = −gain ของ sector ที่ให้บริการ (รวม pathloss + antenna gain) เทียบกับ pathloss_db ที่โทรศัพท์รายงาน
    model_sinr_max_db      = SINR เมื่อทุก sector ส่งกำลังสูงสุด (โหลดเต็ม) จึงมักต่ำกว่า sinr_db ที่วัดได้ในโหลดจริง
    """
    U = np.arange(problem.n_ues)
    df = net.tp_info.copy()
    df.insert(0, "ue_id", U)
    df["serving_sector"] = problem.serving
    df["serving_name"] = [net.sectors[j].name for j in problem.serving]
    df["x_m"], df["y_m"] = net.test_points[:, 0], net.test_points[:, 1]
    df["dist_m"] = np.hypot(*(net.test_points - net.sector_xy()[problem.serving]).T)
    df["model_coupling_loss_db"] = -10 * np.log10(problem.gain[U, problem.serving])
    df["model_sinr_max_db"] = 10 * np.log10(problem.sinr(np.full(problem.n_sectors, problem.n_levels - 1))[0])
    df.to_csv(run_dir / "test_points.csv", index=False)
    out = {"n_points": int(len(df))}
    if "pathloss_db" in df and df["pathloss_db"].notna().any():
        out["loss_model_minus_measured_db"] = float((df.model_coupling_loss_db - df.pathloss_db.astype(float)).mean())
    for c in ("sinr_db", "cinr_db"):
        if c in df and df[c].notna().any():
            out["sinr_model_minus_measured_db"] = float((df.model_sinr_max_db - df[c].astype(float)).mean())
            break
    return out


def run_experiment(cfg, out_dir=None, verbose=True):
    run_dir = make_run_dir(cfg, out_dir)
    timer = Timer()
    res = dict(name=cfg["experiment"]["name"], run_dir=str(run_dir), skipped={})
    seed = int(cfg["experiment"]["seed"])
    rng = np.random.default_rng(seed)
    dump_config(cfg, run_dir / "config_resolved.yaml")

    # 1-3 ---------------------------------------------------------------
    with timer("1.network"):
        net = build_network(cfg)
    with timer("2.channel"):
        compute_channel(cfg, net, run_dir)
    with timer("3.problem"):
        problem = build_problem(cfg, net)
    res["channel"] = dict(model=net.meta.get("channel_model", cfg["channel"]["model"]),
                          ns3_los_fraction=net.meta.get("ns3_los_fraction"))
    if net.meta.get("channel_fallback"):
        res["skipped"]["channel"] = net.meta["channel_fallback"]
        _log(verbose, f"[channel] {net.meta['channel_fallback']}")
    net.table().to_csv(run_dir / "sectors.csv", index=False)
    pd.DataFrame(10 * np.log10(net.gain), columns=[f"sector{j}" for j in range(net.n_sectors)]
                 ).assign(serving=net.serving, x_m=net.test_points[:, 0], y_m=net.test_points[:, 1]
                          ).to_csv(run_dir / "gain_db.csv", index_label="ue_id")
    if net.tp_info is not None:
        res["measured_vs_model"] = _measured_vs_model(net, problem, run_dir)
        if res["measured_vs_model"]:
            _log(verbose, "[measured] " + ", ".join(f"{k}={v:+.2f}" if isinstance(v, float) else f"{k}={v}"
                                                    for k, v in res["measured_vs_model"].items()))
    res["problem"] = dict(n_sectors=problem.n_sectors, n_levels=problem.n_levels, n_test_points=problem.n_ues,
                          levels_w=problem.levels_w, sinr_target_db=cfg["problem"]["sinr_target_db"],
                          noise_dbm=10 * np.log10(problem.noise_w * 1000), objective=problem.meta["objective"],
                          search_space=problem.n_levels ** problem.n_sectors)
    _log(verbose, f"[channel] model = {res['channel']['model']}")
    _log(verbose, f"[network] {problem.n_sectors} sectors, {problem.n_ues} test points, "
                  f"{problem.n_levels} levels -> {problem.n_levels ** problem.n_sectors} combinations")

    # 4 classical (ระดับโจทย์จริง) ---------------------------------------
    ccfg = cfg["classical"]
    methods = ccfg.get("methods") or []
    sols, ctx = {}, {}
    for m in methods:
        if BASELINES.get_or_raise(m).needs_qubo:
            continue
        with timer(f"4.classical.{m}"):
            sols[m] = run_baseline(m, problem, ccfg, ctx)
        _log(verbose, f"[classical] {m:12s} cost={sols[m].cost} feasible={sols[m].feasible} "
                      f"t={sols[m].time_s:.3f}s {sols[m].info.get('skipped', '')}")
    ref = next((sols[m] for m in ("brute_force", "milp") if m in sols and sols[m].feasible), None)
    ref_cost = ref.cost if ref else None
    ctx["reference_cost"] = ref_cost
    res["reference"] = dict(method=ref.method if ref else None, cost=ref_cost,
                            choice=ref.choice if ref else None)
    if ref is None:
        _log(verbose, "[warn] ไม่พบคำตอบที่ผ่าน SINR (ลด sinr_target_db หรือเพิ่มระดับกำลังส่ง)")

    # 5 QUBO --------------------------------------------------------------
    ecfg = cfg["encoding"]
    with timer("5.qubo.build"):
        qubo, enc, qinfo = build_qubo(problem, ecfg)
    ctx.update(qubo=qubo, encoding=enc)
    if qubo.n <= int(ecfg.get("verify_max_qubits", 22)):
        with timer("5.qubo.verify"):
            x_star, v_star, allv = qubo.exact_minimum(max_qubits=qubo.n)
            c_star = enc.decode(x_star)
            qinfo["ground_state_choice"] = None if c_star is None else c_star.tolist()
            qinfo["ground_state_feasible"] = bool(c_star is not None and problem.feasible(c_star)[0])
            qinfo["ground_state_matches_optimum"] = bool(
                c_star is not None and ref_cost is not None and qinfo["ground_state_feasible"]
                and problem.cost(c_star)[0] <= ref_cost + 1e-6)
            if ref is not None:   # อันดับของคำตอบจริงใน spectrum ของ QUBO (0 = ต่ำสุด)
                v_ref = qubo.value(np.concatenate([enc.encode(ref.choice),
                                                   np.zeros(qubo.n - enc.n_qubits, np.int8)]))
                qinfo["optimum_rank_in_qubo"] = int((allv < v_ref - 1e-9).sum())
    res["qubo"] = qinfo
    _log(verbose, f"[qubo] {enc.name}/{qinfo['constraint_method']}: {qubo.n} qubits "
                  f"(slack {qinfo['n_slack_qubits']}), ground state = optimum? "
                  f"{qinfo.get('ground_state_matches_optimum', 'not checked')}")

    # 6 classical (ระดับ QUBO) -------------------------------------------
    for m in methods:
        if not BASELINES.get_or_raise(m).needs_qubo:
            continue
        with timer(f"6.classical.{m}"):
            sols[m] = run_baseline(m, problem, ccfg, ctx)
        _log(verbose, f"[classical] {m:12s} cost={sols[m].cost} feasible={sols[m].feasible} "
                      f"t={sols[m].time_s:.3f}s")
    res["classical"] = {m: s.__dict__ for m, s in sols.items()}

    # 7 quantum -----------------------------------------------------------
    res["quantum"] = {}
    qcfg = cfg["quantum"]
    if qcfg.get("enabled", True):
        try:
            _run_quantum(cfg, qcfg, qubo, enc, problem, ref_cost, rng, seed, timer, res, verbose)
        except (MissingDependency, NotConfigured, ValueError) as e:
            res["skipped"]["quantum"] = str(e)
            _log(verbose, f"[quantum] ข้าม: {e}")

    # 8 ตรวจด้วย ns-3 -----------------------------------------------------
    _run_validation(cfg, net, problem, sols, ref, res, run_dir, timer, verbose)

    # 9 บันทึก -------------------------------------------------------------
    res["timing_s"] = timer.records
    if cfg["experiment"].get("save_plots", True):
        try:
            from .viz import plot_network
            plot_network(net, problem, sols, run_dir / "network.png")
        except Exception as e:  # ไม่ให้การวาดรูปทำให้ทั้งการทดลองล้ม
            res["skipped"]["plot"] = repr(e)
    with open(run_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(to_jsonable(res), f, ensure_ascii=False, indent=2)
    summary_table(res).to_csv(run_dir / "summary.csv", index=False)
    try:   # รายงานสรุป: สถานี, ผู้ใช้, gain (ns-3/3GPP), ค่าที่ใช้, ผลของทุกวิธี
        from .report import write_report
        write_report(cfg, net, problem, to_jsonable(res), run_dir)
    except Exception as e:  # ไม่ให้รายงานทำให้ทั้งการทดลองล้ม
        res["skipped"]["report"] = repr(e)
        _log(verbose, f"[report] ข้าม: {e!r}")
    _log(verbose, f"[saved] {run_dir}")
    return res


def _run_quantum(cfg, qcfg, qubo, enc, problem, ref_cost, rng, seed, timer, res, verbose):
    acfg, tcfg, scfg = qcfg["ansatz"], qcfg["train"], qcfg["sample"]
    reps_list = acfg.get("reps", [1])
    reps_list = reps_list if isinstance(reps_list, list) else [reps_list]
    evaluator = CostEvaluator(qubo)
    if tcfg.get("backend") == "ibm" and not (qcfg.get("backends", {}).get("ibm") or {}).get("allow_train", False):
        raise ValueError("quantum.train.backend = ibm จะส่งงาน maxiter × restarts ครั้งไปเครื่องจริง (เปลืองโควตามาก) "
                         "— ใช้ train บน numpy/aer แล้ว sample บน ibm หรือตั้ง quantum.backends.ibm.allow_train=true ถ้าตั้งใจ")
    with timer("7.quantum.backend_setup"):
        train_be = make_backend(tcfg.get("backend", "numpy"), qcfg, qubo.n, seed)
        try:
            sample_be = make_backend(scfg.get("backend", "aer"), qcfg, qubo.n, seed)
            sample_name = scfg.get("backend", "aer")
        except (MissingDependency, NotConfigured) as e:
            fb = scfg.get("fallback")
            if fb:
                res["skipped"]["sample_backend"] = f"{e} -> ใช้ {fb} แทน"
                _log(verbose, f"[quantum] sample backend ใช้ไม่ได้ ({e}) -> ใช้ {fb}")
                sample_be, sample_name = make_backend(fb, qcfg, qubo.n, seed), fb
            else:   # ยัง train และนับเกตได้ แต่ไม่มีผลการวัด
                res["skipped"]["sample_backend"] = str(e)
                _log(verbose, f"[quantum] sample backend ใช้ไม่ได้: {e}")
                sample_be, sample_name = None, None
    rcfg = qcfg.get("resources") or {}
    run_dir = Path(res["run_dir"])
    prev = None
    try:
        _quantum_loop(reps_list, acfg, tcfg, scfg, rcfg, qubo, enc, problem, ref_cost, rng, seed, timer, res,
                      verbose, evaluator, train_be, sample_be, sample_name, run_dir, prev)
    finally:   # ปิด session/batch ของ IBM เสมอ และบันทึก job ที่ส่งไป (รวม job ที่ยังไม่เสร็จ)
        for be in {id(b): b for b in (train_be, sample_be) if b is not None}.values():
            if hasattr(be, "jobs"):
                res["ibm"] = dict(backend=be.backend.name, jobs=be.jobs)
                res["ibm_job_ids"] = be.job_ids
            if hasattr(be, "close"):
                be.close()


def _quantum_loop(reps_list, acfg, tcfg, scfg, rcfg, qubo, enc, problem, ref_cost, rng, seed, timer, res,
                  verbose, evaluator, train_be, sample_be, sample_name, run_dir, prev):
    for p in reps_list:
        key = f"p{p}"
        ansatz = make_ansatz(acfg.get("name", "qaoa"), qubo, enc, p, acfg)
        starts = list(ansatz.warm_start_from(prev)) if tcfg.get("layerwise_warm_start", True) else []
        starts += [ansatz.initial_params(rng) for _ in range(int(tcfg.get("restarts", 5)))]
        with timer(f"7.quantum.{key}.train"):
            theta, fval, tinfo = train(ansatz, train_be, evaluator, tcfg, starts, rng)
        prev = theta
        out = dict(reps=p, n_params=int(len(theta)), params=theta, train_value=fval, train=tinfo,
                   train_backend=tcfg.get("backend", "numpy"), sample_backend=sample_name)
        try:
            if sample_be is None:
                raise NotConfigured(res["skipped"]["sample_backend"])
            shots = int(scfg.get("shots", 4096))
            with timer(f"7.quantum.{key}.sample"):
                idx, w = sample_be.distribution(ansatz, theta, shots)
            if getattr(sample_be, "last_counts", None) is not None:   # ผลดิบจากเครื่องจริง เก็บไว้วิเคราะห์ภายหลัง
                (run_dir / f"ibm_counts_{key}.json").write_text(json.dumps(sample_be.last_counts), encoding="utf-8")
                out["ibm_job"] = sample_be.jobs[-1]
                sample_be.last_counts = None
            exact = None
            if sample_be.exact and scfg.get("emulate_shots", True):
                # backend แบบ exact: สุ่ม shot จากการแจกแจงเพื่อให้ "คำตอบที่ดีที่สุดที่พบ" เทียบกับเครื่องจริงได้
                exact = distribution_metrics(idx, w, qubo, enc, problem, ref_cost, top_k=0)
                cnt = rng.multinomial(shots, w / w.sum())
                idx, w = idx[cnt > 0], cnt[cnt > 0].astype(float)
            out["metrics"] = distribution_metrics(idx, w, qubo, enc, problem, ref_cost)
            if exact is not None:
                out["metrics"]["exact"] = {k: exact.get(k) for k in
                                           ("expected_qubo", "p_valid", "p_feasible", "p_optimal")}
        except (MissingDependency, NotConfigured) as e:
            out["metrics"] = None
            out["skipped_sample"] = str(e)
        try:
            with timer(f"7.quantum.{key}.resources"):
                qc = ansatz.circuit(theta)
                out["resources"] = circuit_resources(qc, rcfg, seed, pass_manager=getattr(sample_be, "pm", None))
            if rcfg.get("export_qasm", True):   # วงจรพร้อมพารามิเตอร์ ใช้ส่งเครื่องจริง/เครื่องมืออื่นได้
                qasm3 = __import__("qiskit.qasm3", fromlist=["dumps"])
                (run_dir / f"circuit_{acfg.get('name', 'qaoa')}_{key}.qasm").write_text(
                    qasm3.dumps(qc.decompose(["state_preparation", "xx_plus_yy"])), encoding="utf-8")
        except (MissingDependency, NotConfigured) as e:
            out["resources"] = out.get("resources")
            out["skipped_resources"] = str(e)
        res["quantum"][key] = out
        m = out["metrics"] or {}
        r = (out["resources"] or {}).get("transpiled") or {}
        _log(verbose, f"[quantum] {acfg.get('name')} p={p}: train={fval:.4f}  P(opt)={m.get('p_optimal', float('nan')):.3f}"
                      f"  P(feas)={m.get('p_feasible', float('nan')):.3f}  best={m.get('best_cost')}"
                      f"  depth={r.get('depth')} 2q={r.get('n_2q')}")


def _run_validation(cfg, net, problem, sols, ref, res, run_dir, timer, verbose):
    vcfg = cfg.get("validation") or {}
    res["validation"] = {}
    ns3_errors = (MissingDependency, NotConfigured, RuntimeError, OSError, ValueError, subprocess.TimeoutExpired)
    gc = vcfg.get("ns3_gain_compare") or {}
    if gc.get("enabled", False) and not str(res["channel"]["model"]).startswith("ns3"):
        try:
            from ..ns3.validate import gain_compare
            with timer("8.validation.ns3_gain_compare"):
                out = gain_compare(cfg, net, problem, ref.choice if ref else None, run_dir)
            res["validation"]["ns3_gain_compare"] = out
            _log(verbose, f"[ns-3 gain] ต่างจาก {res['channel']['model']}: เฉลี่ย {out['mean_db']:+.2f} dB, "
                          f"สูงสุด {out['max_abs_db']:.2f} dB; คำตอบอ้างอิงผ่าน SINR ด้วย gain ของ ns-3? "
                          f"{out.get('reference_feasible_ns3_gain')}")
        except ns3_errors as e:
            res["skipped"]["ns3_gain_compare"] = str(e).splitlines()[0]
            _log(verbose, f"[ns-3 gain] ข้าม: {res['skipped']['ns3_gain_compare']}")
    lc = vcfg.get("ns3_lte") or {}
    if lc.get("enabled", False):
        try:
            from ..ns3.validate import candidates, run_lte
            cands = candidates(res, sols, problem, lc.get("methods", "all"))
            with timer("8.validation.ns3_lte"):
                out = run_lte(cfg, net, problem, cands, run_dir)
            res["validation"]["ns3_lte"] = out
            for m, v in out["methods"].items():
                _log(verbose, f"[ns-3 LTE] {m:12s} min SINR: ทำนาย {v['predicted_min_sinr_db']:6.2f} dB, "
                              f"ns-3 {v['ns3_min_sinr_db'] if v['ns3_min_sinr_db'] is None else round(v['ns3_min_sinr_db'], 2)} dB"
                              f" -> ผ่าน SINR ใน ns-3? {v['ns3_feasible']}")
        except ns3_errors as e:
            res["skipped"]["ns3_lte"] = str(e).splitlines()[0]
            _log(verbose, f"[ns-3 LTE] ข้าม: {res['skipped']['ns3_lte']}")


def summary_table(res):
    """ตารางสรุปหนึ่งแถวต่อวิธี (classical และ quantum แต่ละ p)"""
    ref = res["reference"]["cost"]
    rows = []
    for m, s in res["classical"].items():
        gap = (s["cost"] - ref) if (s["cost"] is not None and ref is not None) else None
        rows.append(dict(method=m, kind="classical", cost=s["cost"], feasible=s["feasible"],
                         gap_to_opt=gap, p_optimal=s["info"].get("frac_optimal"), time_s=s["time_s"]))
    q = res.get("qubo", {})
    for key, o in res["quantum"].items():
        m = o.get("metrics") or {}
        r = (o.get("resources") or {}).get("transpiled") or {}
        t = res.get("timing_s", {})
        rows.append(dict(method=f"quantum_{key}", kind="quantum", cost=m.get("best_cost"),
                         feasible=m.get("best_cost") is not None,
                         gap_to_opt=(m["best_cost"] - ref) if (m.get("best_cost") is not None and ref is not None) else None,
                         p_optimal=m.get("p_optimal"), p_feasible=m.get("p_feasible"), p_valid=m.get("p_valid"),
                         n_qubits=q.get("n_qubits"), depth=r.get("depth"), n_2q=r.get("n_2q"),
                         time_s=t.get(f"7.quantum.{key}.train", 0) + t.get(f"7.quantum.{key}.sample", 0)))
    lte = ((res.get("validation") or {}).get("ns3_lte") or {}).get("methods") or {}
    for r in rows:
        v = lte.get(r["method"])
        if v:
            r.update(ns3_min_sinr_db=v["ns3_min_sinr_db"], ns3_feasible=v["ns3_feasible"])
    return pd.DataFrame(rows)


def safe_run(cfg, out_dir=None, verbose=True):
    try:
        return run_experiment(cfg, out_dir, verbose)
    except Exception as e:
        return dict(error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc())
