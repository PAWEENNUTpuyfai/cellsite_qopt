"""โหลด config แบบ YAML: ค่าตั้งต้น (configs/default.yaml) -> ไฟล์ของผู้ใช้ -> --set key=value"""
import copy
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"


def deep_update(base, upd):
    for k, v in (upd or {}).items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_update(base[k], v)
        else:
            base[k] = copy.deepcopy(v)
    return base


def get_dotted(cfg, key, default=None):
    cur = cfg
    for part in key.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def set_dotted(cfg, key, value):
    parts = key.split(".")
    cur = cfg
    for part in parts[:-1]:
        cur = cur.setdefault(part, {})
    cur[parts[-1]] = value


def parse_override(text):
    """'encoding.name=unary' -> ('encoding.name', 'unary')  ค่าแปลงด้วย YAML (ตัวเลข/ลิสต์/true ได้)"""
    key, _, val = text.partition("=")
    return key.strip(), yaml.safe_load(val)


def load_config(path=None, overrides=()):
    with open(DEFAULT_CONFIG, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if path:
        with open(resolve_path(path), encoding="utf-8") as f:
            deep_update(cfg, yaml.safe_load(f) or {})
    for ov in overrides:
        k, v = parse_override(ov) if isinstance(ov, str) else ov
        set_dotted(cfg, k, v)
    return cfg


def resolve_path(p):
    """path แบบสัมพัทธ์ให้นับจากโฟลเดอร์โปรเจกต์"""
    if p is None:
        return None
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


def dump_config(cfg, path):
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
