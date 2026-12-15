"""ขั้น 0 (รันบนเครื่องที่มี ns-3 เช่น Windows + WSL): เสา + จุดทดสอบ + channel gain + noise จาก ns-3

    python split/stage0_ns3.py -c configs/examples/vienna_lte.yaml
    python split/stage0_ns3.py -c configs/examples/vienna_lte.yaml --set network.file.select.max_sectors=30

ใช้เมื่อ HPC ไม่มี ns-3: ns-3 ส่วนนี้เบา (รันครั้งเดียว) ส่วนที่หนักตามขนาดโจทย์ (classical, train QAOA) ไปทำบน HPC
ผล -> <job dir>/stage0_ns3/  (ns3_bundle.pkl, sectors.csv, gain_db.csv, ns3/gain/, network.png)
แล้วคัดลอกทั้ง <job dir> (หรือแค่ ns3_bundle.pkl) ไป HPC และรัน
    python split/stage1_hpc.py --from-stage0 <job dir> -c split/configs/hpc.yaml
ns-3 ใช้อีกครั้งตอนตรวจคำตอบ: กลับมาเครื่องนี้แล้วรัน  python split/stage3_merge.py <job dir> --validate
"""
import argparse

import common  # noqa: F401
from common import NS3_BUNDLE_NAME, STAGE0, load_cfg, new_job_dir, save_bundle, utf8_stdout, write_json

import numpy as np
import pandas as pd

from qcellopt.channel import compute_channel
from qcellopt.config import dump_config
from qcellopt.network import build_network
from qcellopt.utils import Timer


def log(*a):
    print(*a, flush=True)


def run_stage0(cfg, job_dir):
    run_dir = job_dir / STAGE0
    run_dir.mkdir(parents=True, exist_ok=True)
    dump_config(cfg, run_dir / "config_resolved.yaml")
    timer = Timer()
    with timer("1.network"):
        net = build_network(cfg)
    with timer("2.channel"):
        compute_channel(cfg, net, run_dir)
    model = net.meta.get("channel_model", cfg["channel"]["model"])
    if not str(model).startswith("ns3"):
        log(f"[warn] gain ไม่ได้มาจาก ns-3 (model = {model}) {net.meta.get('channel_fallback', '')}")
    net.table().to_csv(run_dir / "sectors.csv", index=False)
    pd.DataFrame(10 * np.log10(net.gain), columns=[f"sector{j}" for j in range(net.n_sectors)]
                 ).assign(serving=net.serving, x_m=net.test_points[:, 0], y_m=net.test_points[:, 1]
                          ).to_csv(run_dir / "gain_db.csv", index_label="ue_id")
    info = dict(channel_model=model, n_sectors=net.n_sectors, n_test_points=int(len(net.test_points)),
                noise_dbm=10 * np.log10(net.meta["noise_w"] * 1000), noise_source=net.meta.get("noise_source"),
                ns3_los_fraction=net.meta.get("ns3_los_fraction"),
                skipped={k: net.meta[f"{k}_fallback"] for k in ("channel", "noise") if net.meta.get(f"{k}_fallback")},
                timing_s=timer.records)
    write_json(info, run_dir / "stage0.json")
    save_bundle(dict(cfg=cfg, net=net, timing_s=timer.records), run_dir / NS3_BUNDLE_NAME)
    log(f"[stage0] {model}: {net.n_sectors} sectors, {len(net.test_points)} test points, "
        f"noise {info['noise_dbm']:.2f} dBm ({info['noise_source']})")
    log(f"[saved] {run_dir}")
    log(f"[next ] คัดลอก {job_dir} ไป HPC แล้วรัน\n"
        f"        python split/stage1_hpc.py --from-stage0 results/split/{job_dir.name} -c split/configs/hpc.yaml\n"
        f"        (หรือ sbatch --export=ALL,STAGE0=results/split/{job_dir.name} split/hpc/stage1.slurm)")
    return net


if __name__ == "__main__":
    utf8_stdout()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-c", "--config", action="append", default=[], help="ไฟล์ YAML ของโจทย์ (ใส่ได้หลายไฟล์)")
    ap.add_argument("--set", action="append", default=[], help="แก้ค่าแบบ key.sub=value")
    ap.add_argument("-o", "--out", default=None, help="โฟลเดอร์งาน (ไม่ใส่ = results/split/<name>_<เวลา>)")
    ap.add_argument("--allow-fallback", action="store_true",
                    help="ยอมใช้ channel.fallback (สูตร analytic) ถ้า ns-3 ใช้ไม่ได้ — ค่าตั้งต้นคือหยุดพร้อม error")
    a = ap.parse_args()
    cfg = load_cfg(a.config, a.set)
    if not a.allow_fallback:
        cfg["channel"]["fallback"] = None
    run_stage0(cfg, new_job_dir(cfg, a.out))
