"""เครื่องมือกลาง: registry, จับเวลา, แปลงหน่วย, import แบบ lazy, แปลงผลเป็น JSON"""
import importlib
import time
from contextlib import contextmanager

import numpy as np


class Registry(dict):
    """ตารางชื่อ -> ฟังก์ชัน/คลาส ใช้ทำให้ทุกจุดเลือกวิธีได้จากไฟล์ config
    เพิ่มวิธีใหม่ด้วย  @REG.register("ชื่อ")  แล้วใช้ชื่อนั้นใน config ได้ทันที"""

    def __init__(self, kind):
        super().__init__()
        self.kind = kind

    def register(self, name, **attrs):
        def deco(obj):
            for k, v in attrs.items():
                setattr(obj, k, v)
            self[name] = obj
            return obj
        return deco

    def get_or_raise(self, name):
        if name not in self:
            raise KeyError(f"{self.kind} = '{name}' ไม่รู้จัก  ตัวเลือกที่มี: {sorted(self)}")
        return self[name]


class MissingDependency(ImportError):
    """ยังไม่ได้ติดตั้งแพ็กเกจที่ขั้นนี้ต้องใช้"""


class NotConfigured(RuntimeError):
    """ส่วนที่ต้องเติมค่าก่อนใช้งาน (ดู docs/TODO_TO_RUN.md)"""


def require(module, purpose=""):
    try:
        return importlib.import_module(module)
    except ImportError as e:
        raise MissingDependency(
            f"ต้องติดตั้ง '{module}' เพื่อ{purpose}  (pip install -r requirements.txt)") from e


class Timer:
    """จับเวลาแต่ละขั้น:  with timer("qubo.build"): ..."""

    def __init__(self):
        self.records = {}

    @contextmanager
    def __call__(self, name):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.records[name] = self.records.get(name, 0.0) + time.perf_counter() - t0


def dbm_to_w(dbm):
    return 10 ** ((np.asarray(dbm, float) - 30) / 10)


def w_to_dbm(w):
    w = np.asarray(w, float)
    with np.errstate(divide="ignore"):
        return 10 * np.log10(w) + 30


def bits_from_index(idx, n):
    """index ของสถานะฐาน -> bit (คอลัมน์ v = คิวบิต v) แบบ little-endian เหมือน Qiskit"""
    idx = np.asarray(idx, dtype=np.int64)
    return ((idx[:, None] >> np.arange(n)) & 1).astype(np.int8)


def bitstring(x):
    """แสดง bit เรียง x_0 x_1 ... x_{N-1} (ซ้ายไปขวา)"""
    return "".join(str(int(b)) for b in x)


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return v if np.isfinite(v) else None
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def load_dotenv(path=None, override=False):
    """อ่านไฟล์ .env (KEY=VALUE ต่อบรรทัด) เข้า os.environ — ไม่ต้องติดตั้ง python-dotenv
    path=None: หา .env ในโฟลเดอร์ปัจจุบันและโฟลเดอร์โปรเจกต์   คืนรายชื่อตัวแปรที่ตั้ง (ไม่คืนค่า)"""
    import os
    from pathlib import Path
    cands = [Path(path)] if path else [Path.cwd() / ".env", Path(__file__).resolve().parent.parent / ".env"]
    done = []
    for p in cands:
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k, v = k.strip().removeprefix("export ").strip(), v.strip().strip('"').strip("'")
            if k and (override or k not in os.environ):
                os.environ[k] = v
                done.append(k)
        break
    return done
