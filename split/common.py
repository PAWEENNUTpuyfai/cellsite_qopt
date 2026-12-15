"""ส่วนกลางของการรันแบบแยกขั้น (split/) — ไม่แก้โค้ดเดิมใน qcellopt/ เลย แค่เรียกใช้

โฟลเดอร์งานหนึ่งชุด (job dir) หน้าตาแบบนี้
    results/split/<name>_<เวลา>/
      stage1_hpc/   ขั้น 1 (HPC)  : ns-3 + classical + QUBO + (ไม่บังคับ) train พารามิเตอร์ควอนตัมบนเครื่องจำลอง
                     bundle.pkl  <- ไฟล์เดียวที่ต้องคัดลอกไปเครื่องที่ส่งงาน IBM
      stage2_ibm/   ขั้น 2 (IBM)  : sample วงจรบนเครื่องควอนตัมจริง (ใช้พารามิเตอร์จาก bundle.pkl)
      final/        ขั้น 3 (รวม)  : รวมผล + (ไม่บังคับ) ตรวจคำตอบของควอนตัมด้วย ns-3 LTE บน HPC
"""
import copy
import datetime as dt
import json
import pickle
import sys
from pathlib import Path

SPLIT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SPLIT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:          # ให้ import qcellopt ได้ไม่ว่าจะเรียกจากโฟลเดอร์ไหน
    sys.path.insert(0, str(PROJECT_ROOT))

import yaml  # noqa: E402

from qcellopt.config import deep_update, load_config, parse_override, resolve_path, set_dotted  # noqa: E402
from qcellopt.utils import to_jsonable  # noqa: E402

BUNDLE_NAME = "bundle.pkl"
BUNDLE_VERSION = 1
STAGE1, STAGE2, FINAL = "stage1_hpc", "stage2_ibm", "final"
# ส่วนของ config ที่ขั้น 2 แก้ได้ (ส่วนอื่นกำหนดโจทย์ — ถ้าเปลี่ยนต้องรันขั้น 1 ใหม่)
STAGE2_EDITABLE = ("quantum", "experiment")


def utf8_stdout():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8")
        except Exception:
            pass


def load_cfg(paths=(), overrides=()):
    """configs/default.yaml -> ไฟล์ -c ทีละไฟล์ตามลำดับ (ซ้อนกันได้ เช่น config โจทย์ + split/configs/hpc.yaml) -> --set"""
    paths = [p for p in (paths or []) if p]
    cfg = load_config(paths[0] if paths else None)
    for p in paths[1:]:
        with open(resolve_path(p), encoding="utf-8") as f:
            deep_update(cfg, yaml.safe_load(f) or {})
    for ov in overrides or []:
        set_dotted(cfg, *parse_override(ov))
    return cfg


def apply_stage2_overrides(cfg, paths=(), overrides=()):
    """ขั้น 2: แก้ได้เฉพาะ quantum.* / experiment.* (โจทย์ต้องเหมือนขั้น 1 ทุกอย่าง ไม่งั้นเทียบกันไม่ได้)"""
    cfg = copy.deepcopy(cfg)
    for p in paths or []:
        with open(resolve_path(p), encoding="utf-8") as f:
            upd = yaml.safe_load(f) or {}
        bad = [k for k in upd if k not in STAGE2_EDITABLE]
        if bad:
            raise SystemExit(f"{p}: ขั้น 2 แก้ได้เฉพาะ {STAGE2_EDITABLE} แต่พบ {bad} — ส่วนนี้กำหนดโจทย์ ต้องรันขั้น 1 ใหม่")
        deep_update(cfg, upd)
    for ov in overrides or []:
        k, v = parse_override(ov)
        if k.split(".")[0] not in STAGE2_EDITABLE:
            raise SystemExit(f"--set {k}: ขั้น 2 แก้ได้เฉพาะ {STAGE2_EDITABLE} — ส่วนนี้กำหนดโจทย์ ต้องรันขั้น 1 ใหม่")
        set_dotted(cfg, k, v)
    return cfg


def new_job_dir(cfg, out=None):
    if out:
        d = Path(out)
    else:
        stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        d = resolve_path(cfg["experiment"].get("output_dir", "results")) / "split" / f"{cfg['experiment']['name']}_{stamp}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def find_bundle(path):
    """รับได้ทั้ง path ของ bundle.pkl, โฟลเดอร์ stage1_hpc หรือโฟลเดอร์งาน (job dir)"""
    p = Path(path)
    for cand in (p, p / BUNDLE_NAME, p / STAGE1 / BUNDLE_NAME):
        if cand.is_file():
            return cand
    raise SystemExit(f"ไม่พบ {BUNDLE_NAME} ที่ {p} (ให้ระบุไฟล์ bundle.pkl, โฟลเดอร์ {STAGE1} หรือโฟลเดอร์งาน)")


def save_bundle(bundle, path):
    bundle = dict(bundle, version=BUNDLE_VERSION)
    with open(path, "wb") as f:
        pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_bundle(path):
    with open(path, "rb") as f:
        b = pickle.load(f)
    if b.get("version") != BUNDLE_VERSION:
        raise SystemExit(f"{path}: bundle version {b.get('version')} ไม่ตรงกับโค้ดนี้ ({BUNDLE_VERSION}) — รันขั้น 1 ใหม่")
    return b


def write_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(to_jsonable(obj), f, ensure_ascii=False, indent=2)


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def quantum_fingerprint(cfg):
    """สิ่งที่ต้องเหมือนกันจึงใช้พารามิเตอร์ (γ, β) จากขั้น 1 ได้: encoding + ansatz (ไม่รวม reps)"""
    a = copy.deepcopy(cfg["quantum"]["ansatz"])
    a.pop("reps", None)
    return json.dumps(dict(encoding=cfg["encoding"], ansatz=a), sort_keys=True, default=str)
