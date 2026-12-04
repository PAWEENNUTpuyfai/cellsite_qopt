"""ตรวจคำตอบด้วย ns-3 (ขั้น 8 ของ pipeline)

ns3_lte      : เอากำลังส่งที่แต่ละวิธีหาได้ (classical / quantum) ไปจำลองระบบ LTE downlink เต็มรูปใน ns-3
               (--mode=lte) แล้ววัด SINR ที่ UE รายงานจริง เทียบกับ SINR ที่ optimizer ทำนาย
               -> บอกได้ว่าคำตอบ "ผ่านเงื่อนไข SINR" ในการจำลองระดับระบบหรือไม่
               ช่องสัญญาณของ LTE (validation.ns3_lte.channel)
                 ns3_model   : propagation 3GPP ของ ns-3 เอง (ตรวจข้ามโมเดล เช่น เมื่อแก้โจทย์ด้วยสูตร analytic)
                 gain_matrix : gain ชุดเดียวกับที่ optimizer ใช้ (ตรวจเฉพาะผลระดับระบบ: PHY, noise, RRC)
                 auto        : gain_matrix ถ้า channel.model เป็น ns-3 (realization เดียวกัน แม้มี shadowing/สุ่ม LOS)
                               ไม่เช่นนั้น ns3_model
gain_compare : (เมื่อ channel.model ไม่ใช่ ns-3) ขอ gain จาก ns-3 มาเทียบกับ gain ที่ใช้แก้โจทย์
               และตรวจว่าคำตอบอ้างอิงยังผ่าน SINR ถ้าช่องสัญญาณเป็นแบบ ns-3

ข้อสังเกตเรื่องความต่างของ SINR ที่ทำนาย กับ SINR จาก ns-3 LTE
  - noise: Python ใช้ bandwidth_hz ทั้งหมด ส่วน LTE วัด noise บน nRb × 180 kHz (10 MHz -> 50 RB = 9 MHz, ต่างกัน 0.46 dB)
  - gain : ถ้า channel.model = 3gpp_analytic แต่ ns-3 ใช้ UMa/UMi/RMa ค่า path loss ต่างกันตามโมเดล
  - ช่องสัญญาณ LTE ไม่มี fading (ค่าตั้งต้น) และวัด SINR จากช่องควบคุม = interference เต็มโหลด ตรงกับสมมติฐานของโจทย์
"""
from pathlib import Path

import numpy as np
import pandas as pd

from . import channel_args, export_scenario, get_runner, load_gain_csv, ns3_gain

LTE_RB = {1.4e6: 6, 3e6: 15, 5e6: 25, 10e6: 50, 15e6: 75, 20e6: 100}
OFF_DBM = -100.0   # sector ที่ปิด (p = 0) ให้ส่ง -100 dBm (เท่ากับไม่ส่ง)


def n_rb_for(bandwidth_hz):
    bw = min(LTE_RB, key=lambda b: abs(b - float(bandwidth_hz)))
    return LTE_RB[bw]


def candidates(res, sols, problem, wanted):
    """รวบรวมคำตอบที่จะตรวจ: {ชื่อ: choice}  wanted = all หรือ ลิสต์ชื่อ (classical, quantum_p1, ...)"""
    out = {}
    for m, s in sols.items():
        if s.choice is not None:
            out[m] = list(map(int, s.choice))
    for key, o in (res.get("quantum") or {}).items():
        ch = ((o.get("metrics") or {}).get("best_choice"))
        if ch is not None:
            out[f"quantum_{key}"] = list(map(int, ch))
    if wanted not in (None, "all"):
        out = {k: v for k, v in out.items() if k in set(wanted)}
    return out


def run_lte(cfg, net, problem, cands, run_dir):
    vc = (cfg.get("validation") or {}).get("ns3_lte") or {}
    ch = cfg["channel"]
    runner = get_runner(ch.get("ns3") or {})
    nz = ch.get("noise") or {}
    n_rb = int(vc.get("n_rb") or n_rb_for(nz.get("bandwidth_hz", 10e6)))
    nf = float(nz.get("noise_figure_db", 9.0))
    args = dict(mode="lte", **channel_args(cfg), nRb=n_rb, noiseFigure=nf,
                simTime=float(vc.get("sim_time_s", 0.4)), warmup=float(vc.get("warmup_s", 0.1)))
    base = Path(run_dir) / "ns3" / "lte"
    target_db = float(cfg["problem"]["sinr_target_db"])
    tol = float(vc.get("tolerance_db", 0.0))
    lte_noise_w = 10 ** ((-174 + 10 * np.log10(n_rb * 180e3) + nf - 30) / 10)
    chan = vc.get("channel", "auto") or "auto"
    if chan == "auto":
        chan = "gain_matrix" if str(net.meta.get("channel_model", ch["model"])).startswith("ns3") else "ns3_model"
    if chan not in ("gain_matrix", "ns3_model"):
        raise ValueError(f"validation.ns3_lte.channel = {chan} ไม่รู้จัก (auto | ns3_model | gain_matrix)")
    if chan == "gain_matrix":
        args["gainIn"] = "gain_in.csv"

    done, methods, rows = {}, {}, []
    for name, choice in cands.items():
        key = tuple(choice)
        if key not in done:                       # คำตอบเดียวกันรันครั้งเดียว
            d = base / f"cfg{len(done)}"
            export_scenario(net, d)
            p_w = problem.levels_w[np.array(choice)]
            p_dbm = np.where(p_w > 0, 10 * np.log10(np.maximum(p_w, 1e-30)) + 30, OFF_DBM)
            pd.DataFrame(dict(sector_id=np.arange(net.n_sectors), power_dbm=p_dbm)).to_csv(d / "powers.csv", index=False)
            if chan == "gain_matrix":
                Ui, Si = np.meshgrid(np.arange(problem.n_ues), np.arange(net.n_sectors), indexing="ij")
                pd.DataFrame(dict(ue_id=Ui.ravel(), sector_id=Si.ravel(),
                                  gain_db=10 * np.log10(net.gain).ravel())).to_csv(d / "gain_in.csv", index=False)
            runner.run(d, args)
            sinr = pd.read_csv(d / "sinr.csv").sort_values("ue_id")
            G_lte = load_gain_csv(d / "gain_lte.csv", net)
            done[key] = (d, sinr, G_lte, p_w)
        d, sinr, G_lte, p_w = done[key]
        ns3_db = sinr.sinr_db.to_numpy(float)
        pred_db = 10 * np.log10(problem.sinr(np.array(choice))[0])
        # SINR ที่ทำนายจาก gain ของช่องสัญญาณ LTE เอง + noise แบบ LTE (ตรวจว่า PHY ของ ns-3 ตรงกับสูตร)
        U = np.arange(problem.n_ues)
        sig = G_lte[U, problem.serving] * p_w[problem.serving]
        pred_lte_db = 10 * np.log10(sig / (G_lte @ p_w - sig + lte_noise_w))
        ok = np.isfinite(ns3_db)
        feas = bool(ok.all() and np.all(ns3_db >= target_db - tol))
        methods[name] = dict(
            choice=list(choice), power_dbm=[None if p <= 0 else float(10 * np.log10(p) + 30) for p in p_w],
            run_dir=str(d), predicted_feasible=bool(problem.feasible(np.array(choice))[0]), ns3_feasible=feas,
            ns3_min_sinr_db=float(np.nanmin(ns3_db)) if ok.any() else None,
            predicted_min_sinr_db=float(pred_db.min()),
            error_db_mean=float(np.nanmean(ns3_db - pred_db)) if ok.any() else None,
            error_db_max_abs=float(np.nanmax(np.abs(ns3_db - pred_db))) if ok.any() else None,
            phy_check_max_abs_db=float(np.nanmax(np.abs(ns3_db - pred_lte_db))) if ok.any() else None,
            n_ue_below_target=int(np.sum(~ok | (ns3_db < target_db - tol))),
            n_ue_no_report=int((~ok).sum()))
        for u in range(problem.n_ues):
            rows.append(dict(method=name, ue_id=u, serving_sector=int(problem.serving[u]),
                             predicted_sinr_db=float(pred_db[u]), ns3_sinr_db=float(ns3_db[u]),
                             ns3_rsrp_dbm=float(sinr.rsrp_dbm.iloc[u]), pred_lte_gain_sinr_db=float(pred_lte_db[u]),
                             target_db=target_db))
    pd.DataFrame(rows).to_csv(Path(run_dir) / "ns3_validation.csv", index=False)
    return dict(settings=dict(channel=chan, n_rb=n_rb, noise_figure_db=nf, sim_time_s=args["simTime"], warmup_s=args["warmup"],
                              scenario=args["scenario"], condition=args["condition"], shadowing=args["shadowing"],
                              frequency_hz=args["frequency"], tolerance_db=tol,
                              noise_bw_diff_db=float(10 * np.log10(float(nz.get("bandwidth_hz", 10e6)) / (n_rb * 180e3)))),
                n_simulations=len(done), methods=methods)


def gain_compare(cfg, net, problem, ref_choice, run_dir):
    """เทียบ gain ที่ใช้แก้โจทย์ กับ gain จาก ns-3 (โหมด gain)"""
    G3, los = ns3_gain(cfg, net, Path(run_dir) / "ns3" / "gain_compare")
    diff = 10 * np.log10(G3) - 10 * np.log10(net.gain)
    U = np.arange(problem.n_ues)
    out = dict(mean_db=float(diff.mean()), std_db=float(diff.std()), max_abs_db=float(np.abs(diff).max()),
               serving_mean_db=float(diff[U, problem.serving].mean()), los_fraction=float((los == 1).mean()))
    if ref_choice is not None:   # คำตอบอ้างอิงยังผ่าน SINR ถ้าช่องสัญญาณเป็นแบบ ns-3 หรือไม่
        c = np.array(ref_choice)
        P = problem.levels_w[c]
        sig = G3[U, problem.serving] * P[problem.serving]
        s_db = 10 * np.log10(sig / (G3 @ P - sig + problem.noise_w))
        out.update(reference_min_sinr_db_ns3_gain=float(s_db.min()),
                   reference_feasible_ns3_gain=bool(np.all(s_db >= 10 * np.log10(problem.sinr_target) - 1e-9)))
    return out
