"""สะพานเชื่อม ns-3 (ใช้ร่วมกันโดย channel.model = ns3_run และ validation.ns3_lte)

โปรแกรมฝั่ง ns-3: ns3/cellsite-ns3/cellsite-ns3.cc  (โหมด gain และ lte)
ลำดับ:  ส่งออก sites.csv / ues.csv (/ powers.csv)  ->  ./ns3 run --no-build --cwd=<โฟลเดอร์>  ->  อ่าน csv กลับ

launcher
    wsl    : Windows เรียก ns-3 ที่ติดตั้งใน WSL (wsl -e ./ns3 ...)
    native : Linux / macOS เรียก <ns3_root>/ns3 ตรง ๆ
    auto   : Windows -> wsl, อื่น ๆ -> native
ns3_root
    path ของ ns-3 (โฟลเดอร์ที่มีไฟล์ ./ns3) หรือ auto = หา ~/ns-3-dev, ~/ns-3.* ให้เอง
auto_install
    true = คัดลอก cellsite-ns3.cc ไปที่ <ns3_root>/scratch/cellsite-ns3/ แล้ว build เมื่อไฟล์ต่างจากเดิม
"""
import os
import subprocess
from pathlib import Path, PureWindowsPath

import numpy as np
import pandas as pd

from ..config import PROJECT_ROOT
from ..utils import NotConfigured

SOURCE = PROJECT_ROOT / "ns3" / "cellsite-ns3" / "cellsite-ns3.cc"
_RUNNERS = {}   # cache ต่อ process: (launcher, root, distro, program) -> Ns3Runner


def to_wsl_path(p):
    """D:\\cell site\\x -> /mnt/d/cell site/x"""
    p = PureWindowsPath(Path(p).resolve())
    return f"/mnt/{p.drive[0].lower()}/" + "/".join(p.parts[1:])


class Ns3Runner:
    def __init__(self, n3):
        self.cfg = n3
        launcher = n3.get("launcher", "auto") or "auto"
        self.launcher = ("wsl" if os.name == "nt" else "native") if launcher == "auto" else launcher
        self.distro = n3.get("wsl_distro")
        self.program = n3.get("program", "cellsite-ns3")
        self.timeout = float(n3.get("timeout_s", 600))
        root = n3.get("ns3_root", "auto")
        self.root = self._detect_root() if root in (None, "auto") else str(root)
        self.installed = False

    # ---------------------------------------------------------------- คำสั่งพื้นฐาน
    def _prefix(self, cwd=None):
        if self.launcher == "wsl":
            cmd = ["wsl"] + (["-d", self.distro] if self.distro else [])
            return cmd + (["--cd", cwd] if cwd else []) + ["-e"]
        if self.launcher == "native":
            return []
        raise NotConfigured(f"channel.ns3.launcher = {self.launcher} ไม่รู้จัก (auto | wsl | native)")

    def path(self, p):
        """path บน Windows -> path ที่ ns-3 มองเห็น"""
        return to_wsl_path(p) if self.launcher == "wsl" else str(Path(p).resolve())

    def _call(self, args, cwd=None, timeout=None):
        try:
            return subprocess.run(self._prefix(cwd if self.launcher == "wsl" else None) + args,
                                  cwd=None if self.launcher == "wsl" else cwd,
                                  capture_output=True, text=True, encoding="utf-8", errors="replace",
                                  timeout=timeout or self.timeout)
        except FileNotFoundError as e:
            raise NotConfigured(f"เรียก ns-3 ไม่ได้ ({e}) — ติดตั้ง WSL/ns-3 ตาม docs/TODO_TO_RUN.md") from e

    def _detect_root(self):
        script = ('for d in "$HOME/ns-3-dev" "$HOME"/ns-3.* "$HOME"/ns-allinone-*/ns-3*; do '
                  '[ -x "$d/ns3" ] && { cd "$d" && pwd; exit 0; }; done; exit 1')
        r = self._call(["bash", "-c", script], timeout=120)
        if r.returncode != 0 or not r.stdout.strip():
            raise NotConfigured("หา ns-3 ไม่พบ (ลอง ~/ns-3-dev, ~/ns-3.*) — ตั้ง channel.ns3.ns3_root "
                                "เป็นโฟลเดอร์ที่มีไฟล์ ./ns3 หรือดู docs/TODO_TO_RUN.md")
        return r.stdout.strip().splitlines()[-1]

    # ---------------------------------------------------------------- ติดตั้ง/build
    def ensure_program(self):
        if self.installed:
            return
        if not self.cfg.get("auto_install", True):
            self.installed = True
            return
        script = ('src="$1"; root="$2"; prog="$3"; dst="$root/scratch/$prog/$prog.cc"; '
                  '[ -x "$root/ns3" ] || { echo "ไม่พบ ns-3 ที่ $root"; exit 3; }; '
                  'if cmp -s "$src" "$dst" && ls "$root"/build/scratch/"$prog"/ns3*-"$prog"-* >/dev/null 2>&1; '
                  'then echo up-to-date; exit 0; fi; '
                  'mkdir -p "$root/scratch/$prog" && cp "$src" "$dst" && cd "$root" && ./ns3 build "$prog"')
        r = self._call(["bash", "-c", script, "_", self.path(SOURCE), self.root, self.program], timeout=1800)
        if r.returncode == 3:
            raise NotConfigured(f"ไม่พบ ns-3 ที่ {self.root} (ไม่มีไฟล์ ./ns3) — แก้ channel.ns3.ns3_root")
        if r.returncode != 0:
            raise RuntimeError(f"build {self.program} ใน ns-3 ไม่สำเร็จ\n{(r.stdout + r.stderr)[-3000:]}")
        self.installed = True

    # ---------------------------------------------------------------- รัน
    def run(self, work_dir, args, log_name="ns3_stdout.txt"):
        """รัน  <program> <args>  ในโฟลเดอร์ work_dir (ไฟล์อินพุต/เอาต์พุตอ้างแบบสัมพัทธ์)"""
        self.ensure_program()
        work_dir = Path(work_dir)
        prog = " ".join([self.program] + [f"--{k}={_fmt(v)}" for k, v in args.items()])
        ns3 = "./ns3" if self.launcher == "wsl" else str(Path(self.root) / "ns3")
        r = self._call([ns3, "run", "--no-build", f"--cwd={self.path(work_dir)}", prog], cwd=self.root)
        (work_dir / log_name).write_text(f"$ {prog}\n{r.stdout}\n{r.stderr}", encoding="utf-8")
        if r.returncode != 0:
            raise RuntimeError(f"ns-3 ล้มเหลว (code {r.returncode}) ดู {work_dir / log_name}\n{r.stderr[-1500:]}")
        return r


def _fmt(v):
    if isinstance(v, bool):
        return str(v).lower()
    if isinstance(v, float):
        return repr(v)
    return str(v)


def get_runner(n3):
    key = tuple(str(n3.get(k)) for k in ("launcher", "ns3_root", "wsl_distro", "program", "auto_install"))
    if key not in _RUNNERS:
        _RUNNERS[key] = Ns3Runner(n3)
    return _RUNNERS[key]


# ---------------------------------------------------------------- ไฟล์อินพุต/เอาต์พุต
def export_scenario(net, work_dir):
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    rows = [dict(sector_id=s.idx, site_id=str(s.site_id).replace(",", "_"), x=s.x, y=s.y, z=s.height_m,
                 azimuth_deg=s.azimuth_deg,
                 orientation_deg_ns3=(90.0 - s.azimuth_deg) % 360,   # ns-3 วัดมุมจากแกน x ทวนเข็ม
                 tilt_deg=s.tilt_deg) for s in net.sectors]
    pd.DataFrame(rows).to_csv(work_dir / "sites.csv", index=False)
    serving = net.serving if net.serving is not None else -np.ones(len(net.test_points), int)
    pd.DataFrame(dict(ue_id=np.arange(len(net.test_points)), x=net.test_points[:, 0],
                      y=net.test_points[:, 1], z=net.tp_height_m, serving_sector=serving)
                 ).to_csv(work_dir / "ues.csv", index=False)
    return work_dir / "sites.csv", work_dir / "ues.csv"


def load_gain_csv(path, net, with_los=False):
    """gain.csv (ue_id, sector_id, gain_db[, los]) -> เมทริกซ์ gain เชิงเส้น (U, n)"""
    df = pd.read_csv(path)
    U, n = len(net.test_points), net.n_sectors
    G = np.full((U, n), np.nan)
    G[df.ue_id.to_numpy(int), df.sector_id.to_numpy(int)] = df.gain_db.to_numpy(float)
    if np.isnan(G).any():
        raise ValueError(f"{path}: ค่า gain ไม่ครบ {int(np.isnan(G).sum())} คู่ (ต้องมีครบ U×n = {U}×{n})")
    if not with_los:
        return 10 ** (G / 10)
    los = np.full((U, n), -1)
    if "los" in df:
        los[df.ue_id.to_numpy(int), df.sector_id.to_numpy(int)] = df.los.to_numpy(int)
    return 10 ** (G / 10), los


LTE_RB = {1.4e6: 6, 3e6: 15, 5e6: 25, 10e6: 50, 15e6: 75, 20e6: 100}


def lte_n_rb(cfg):
    """จำนวน RB ของ LTE: validation.ns3_lte.n_rb ถ้าตั้งไว้ ไม่เช่นนั้นจาก channel.noise.bandwidth_hz (10 MHz -> 50)
    ใช้ทั้ง noise ของ optimizer (noise.csv) และการจำลอง LTE (validate.run_lte) ให้เป็นค่าเดียวกัน"""
    vc = (cfg.get("validation") or {}).get("ns3_lte") or {}
    if vc.get("n_rb"):
        return int(vc["n_rb"])
    bw = float(((cfg["channel"].get("noise") or {}).get("bandwidth_hz")) or 10e6)
    return LTE_RB[min(LTE_RB, key=lambda b: abs(b - bw))]


def noise_args(cfg):
    """อาร์กิวเมนต์ noise ของ UE (nRb, noiseFigure) ที่ส่งให้ทุกโหมด"""
    nz = cfg["channel"].get("noise") or {}
    return dict(nRb=lte_n_rb(cfg), noiseFigure=float(nz.get("noise_figure_db", 9.0)))


def load_noise_csv(path):
    """noise.csv จาก ns-3 -> dict(noise_w, noise_dbm, n_rb, noise_figure_db, earfcn, bandwidth_hz) หรือ None ถ้าไม่มีไฟล์"""
    path = Path(path)
    if not path.exists():
        return None
    r = pd.read_csv(path).iloc[0]
    return {k: (int(r[k]) if k in ("n_rb", "earfcn") else float(r[k])) for k in r.index}


def ns3_noise(cfg, work_dir):
    """โหมด noise -> dict จาก noise.csv (noise power ที่ UE ของโมดูล lte ใช้จริง)"""
    runner = get_runner(cfg["channel"].get("ns3") or {})
    Path(work_dir).mkdir(parents=True, exist_ok=True)
    runner.run(work_dir, dict(mode="noise", **noise_args(cfg)))
    out = load_noise_csv(Path(work_dir) / "noise.csv")
    if out is None:
        raise RuntimeError(f"ns-3 ไม่ได้เขียน {Path(work_dir) / 'noise.csv'}")
    return out


def channel_args(cfg):
    """อาร์กิวเมนต์ที่ทั้งสองโหมดใช้ร่วมกัน (จาก channel.*)"""
    ch = cfg["channel"]
    n3 = ch.get("ns3") or {}
    ant = ch.get("antenna") or {}
    return dict(frequency=float(ch.get("frequency_ghz", 2.0)) * 1e9,
                scenario=n3.get("scenario", "UMa"), condition=n3.get("condition", "nlos"),
                shadowing=bool(n3.get("shadowing", False)),
                maxGainDbi=float(ant.get("max_gain_dbi", 15.0)), beamwidthDeg=float(ant.get("phi3db_deg", 65.0)),
                vBeamwidthDeg=float(ant.get("theta3db_deg", 10.0)), maxAttenuationDb=float(ant.get("am_db", 20.0)),
                slaVDb=float(ant.get("sla_v_db", 20.0)), useVertical=bool(ant.get("use_vertical", False)),
                seed=int(cfg["experiment"]["seed"]) + 1)


def ns3_gain(cfg, net, work_dir):
    """โหมด gain -> (G เชิงเส้น (U,n), los (U,n))  และเขียน noise.csv ไว้ใน work_dir (อ่านด้วย load_noise_csv)"""
    runner = get_runner(cfg["channel"].get("ns3") or {})
    export_scenario(net, work_dir)
    runner.run(work_dir, dict(mode="gain", **channel_args(cfg), **noise_args(cfg)))
    return load_gain_csv(Path(work_dir) / "gain.csv", net, with_los=True)
