"""ขั้น 3: รวมผลขั้น 1 (HPC: ns-3 + classical + ควอนตัมบนเครื่องจำลอง) กับขั้น 2 (IBM) เป็นรายงานเดียว

    python split/stage3_merge.py <job dir>                 # รวมผลอย่างเดียว (เครื่องไหนก็ได้ ไม่ต้องมี ns-3)
    python split/stage3_merge.py <job dir> --validate      # บน HPC: จำลอง LTE ใน ns-3 ด้วยคำตอบจากเครื่อง IBM ด้วย
    python split/stage3_merge.py <job dir> --stage2 path/to/other/stage2_ibm

ชื่อวิธีในรายงานรวม
    quantum_sim_p1, ...  : ผลจากเครื่องจำลองในขั้น 1
    quantum_p1, ...      : ผลจากขั้น 2 (เครื่อง IBM จริง หรือ backend ที่เลือกในขั้น 2)
ผล -> <job dir>/final/  (results.json, summary.csv, report.xlsx/md, ns3_validation.csv ถ้า --validate)
"""
import argparse
import copy
from pathlib import Path

import common  # noqa: F401
from common import FINAL, STAGE1, STAGE2, find_bundle, load_bundle, read_json, utf8_stdout, write_json

from qcellopt.config import dump_config
from qcellopt.experiments.pipeline import _run_validation, summary_table
from qcellopt.utils import Timer

from stage1_hpc import finish_outputs


def log(*a):
    print(*a, flush=True)


def merge(job, stage2=None, out=None, validate=False):
    bundle_path = find_bundle(job)
    b = load_bundle(bundle_path)
    job_dir = bundle_path.parent.parent if bundle_path.parent.name == STAGE1 else bundle_path.parent
    s2_dir = Path(stage2) if stage2 else job_dir / STAGE2
    s2 = read_json(s2_dir / "results.json") if (s2_dir / "results.json").is_file() else None
    if s2 is None:
        log(f"[merge] ไม่พบผลขั้น 2 ที่ {s2_dir} -> รายงานมีเฉพาะขั้น 1")
    run_dir = Path(out) if out else job_dir / FINAL
    run_dir.mkdir(parents=True, exist_ok=True)

    cfg, net, problem, sols = b["cfg"], b["net"], b["problem"], b["sols"]
    res = copy.deepcopy(b["res"])
    res.update(run_dir=str(run_dir), stage="final", stage1_dir=str(bundle_path.parent),
               stage2_dir=str(s2_dir) if s2 else None)
    timing = {f"stage1.{k}": v for k, v in (res.get("timing_s") or {}).items()}
    # ควอนตัม: เครื่องจำลอง (ขั้น 1) -> sim_pK ; ขั้น 2 -> pK
    res["quantum"] = {f"sim_{k}": o for k, o in (res.get("quantum") or {}).items()}
    for k, v in (b["res"].get("timing_s") or {}).items():
        if k.startswith("7.quantum.p"):
            timing[k.replace("7.quantum.p", "7.quantum.sim_p", 1)] = v
    if s2:
        res["quantum"].update(s2["quantum"])
        for k in ("ibm", "ibm_job_ids"):
            if k in s2:
                res[k] = s2[k]
        res["skipped"].update({f"stage2.{k}": v for k, v in (s2.get("skipped") or {}).items()})
        for k, o in s2["quantum"].items():
            if o.get("skipped_sample"):
                res["skipped"][f"stage2.{k}"] = o["skipped_sample"]
        timing.update({f"stage2.{k}": v for k, v in (s2.get("timing_s") or {}).items()})
        timing.update({k: v for k, v in (s2.get("timing_s") or {}).items() if k.startswith("7.quantum.")})
        cfg = copy.deepcopy(cfg)
        cfg["quantum"] = read_cfg_quantum(s2_dir) or cfg["quantum"]

    if validate:   # จำลองเฉพาะคำตอบที่ยังไม่เคยจำลองในขั้น 1 (cache ของ run_lte)
        timer = Timer()
        ref = sols.get(b["ref_method"]) if b["ref_method"] else None
        cache = {"lte": b.get("lte_done") or {}}
        if b.get("gain_compare") is not None:
            cache["gain_compare"] = b["gain_compare"]
        _run_validation(cfg, net, problem, sols, ref, res, run_dir, timer, True, cache)
        timing.update({f"final.{k}": v for k, v in timer.records.items()})
    else:
        res["skipped"]["final.validation"] = "ไม่ได้ใส่ --validate: ผล ns-3 เป็นของขั้น 1 (ไม่รวมคำตอบจาก IBM)"
    res["timing_s"] = timing

    dump_config(cfg, run_dir / "config_resolved.yaml")
    write_json(res, run_dir / "results.json")
    summary_table(res).to_csv(run_dir / "summary.csv", index=False)
    finish_outputs(cfg, net, problem, sols, res, run_dir)
    print(summary_table(res).to_string(index=False))
    log(f"[saved] {run_dir}")
    return res


def read_cfg_quantum(s2_dir):
    p = Path(s2_dir) / "config_resolved.yaml"
    if not p.is_file():
        return None
    import yaml
    with open(p, encoding="utf-8") as f:
        return (yaml.safe_load(f) or {}).get("quantum")


if __name__ == "__main__":
    utf8_stdout()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("job", help="โฟลเดอร์งาน / โฟลเดอร์ stage1_hpc / bundle.pkl")
    ap.add_argument("--stage2", default=None, help=f"โฟลเดอร์ผลขั้น 2 (ไม่ใส่ = <job dir>/{STAGE2})")
    ap.add_argument("--validate", action="store_true", help="ตรวจคำตอบจากขั้น 2 ด้วย ns-3 LTE (ต้องมี ns-3)")
    ap.add_argument("-o", "--out", default=None, help=f"โฟลเดอร์ผล (ไม่ใส่ = <job dir>/{FINAL})")
    a = ap.parse_args()
    merge(a.job, a.stage2, a.out, a.validate)
