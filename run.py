"""รันการทดลองหนึ่งครั้ง

    python run.py                                   # ค่าตั้งต้น configs/default.yaml
    python run.py -c configs/examples/vienna_lte.yaml
    python run.py --set encoding.name=unary --set quantum.ansatz.reps=[1,2]
"""
import argparse
import sys

from qcellopt.config import load_config
from qcellopt.experiments import run_experiment

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", default=None, help="ไฟล์ YAML (เขียนเฉพาะค่าที่ต่างจาก default)")
    ap.add_argument("--set", action="append", default=[], help="แก้ค่าแบบ key.sub=value (ใช้ได้หลายครั้ง)")
    ap.add_argument("-o", "--out", default=None, help="โฟลเดอร์ผลลัพธ์ (ไม่ใส่ = results/<name>_<เวลา>)")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    res = run_experiment(cfg, args.out)
    from qcellopt.experiments import summary_table
    print(summary_table(res).to_string(index=False))
