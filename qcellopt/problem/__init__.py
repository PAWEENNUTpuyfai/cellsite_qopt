"""โจทย์ควบคุมกำลังส่งแบบไม่ต่อเนื่อง

    min_{k_1..k_n}  Σ_i cost[i, k_i]                        (พลังงานที่ใช้, หรือกำลังส่งรวม)
    s.t.  SINR_u(p) ≥ Γ  ทุกจุดทดสอบ u,   p_i = levels[k_i]

SINR_u = g[u,s] p_s / (Σ_{j≠s} g[u,j] p_j + N0)   โดย s = sector ที่ให้บริการ u
เงื่อนไข SINR เขียนเป็นอสมการเชิงเส้นใน p ได้:
    h_u(p) = g[u,s] p_s - Γ Σ_{j≠s} g[u,j] p_j - Γ N0 ≥ 0
"""
from dataclasses import dataclass, field

import numpy as np

from ..channel import noise_w
from ..utils import Registry, dbm_to_w

OBJECTIVES = Registry("problem.objective")


@OBJECTIVES.register("energy")
def energy_cost(levels_w, em):
    """แบบจำลองพลังงานเชิงเส้นของ Auer et al. (EARTH):  Pin = P0 + Δp·Pout,  ปิดเครื่อง (p=0) = P_sleep"""
    return np.where(levels_w > 0, em.get("P0_w", 130.0) + em.get("delta_p", 4.7) * levels_w,
                    em.get("P_sleep_w", 75.0))


@OBJECTIVES.register("tx_power")
def tx_power_cost(levels_w, em):
    return np.asarray(levels_w, float)


@dataclass
class PowerControlProblem:
    gain: np.ndarray          # (U, n)
    serving: np.ndarray       # (U,)
    levels_w: np.ndarray      # (L,) เรียงจากน้อยไปมาก
    noise_w: float
    sinr_target: float        # เชิงเส้น
    level_cost: np.ndarray    # (n, L) ค่า objective ของ sector i ที่ระดับ k
    meta: dict = field(default_factory=dict)

    @property
    def n_sectors(self):
        return self.gain.shape[1]

    @property
    def n_levels(self):
        return len(self.levels_w)

    @property
    def n_ues(self):
        return self.gain.shape[0]

    def sinr(self, choices):
        """choices (M, n) ระดับของแต่ละ sector -> SINR (M, U) เชิงเส้น"""
        P = self.levels_w[np.atleast_2d(choices)]
        gs = self.gain[np.arange(self.n_ues), self.serving]
        sig = P[:, self.serving] * gs
        return sig / (P @ self.gain.T - sig + self.noise_w)

    def cost(self, choices):
        c = np.atleast_2d(choices)
        return self.level_cost[np.arange(self.n_sectors), c].sum(-1)

    def feasible(self, choices):
        return np.all(self.sinr(choices) >= self.sinr_target * (1 - 1e-9), axis=1)

    def cost_range(self):
        """ผลรวมช่วงของ cost (ใช้ normalize ช่องว่างจากคำตอบที่ดีที่สุด)"""
        return float((self.level_cost.max(1) - self.level_cost.min(1)).sum()) or 1.0

    def constraints(self):
        """h_u = C[u] · p + b[u] ≥ 0   คืน C (U,n), b (U,), scale (U,) สำหรับ normalize"""
        U = np.arange(self.n_ues)
        C = -self.sinr_target * self.gain.copy()
        C[U, self.serving] = self.gain[U, self.serving]
        b = np.full(self.n_ues, -self.sinr_target * self.noise_w)
        scale = self.gain[U, self.serving] * self.levels_w.max()
        return C, b, scale

    def evaluate(self, choice):
        if choice is None:
            return dict(choice=None, cost=None, feasible=False)
        c = np.asarray(choice, int)
        s = self.sinr(c)[0]
        return dict(choice=c.tolist(), power_w=self.levels_w[c].tolist(), cost=float(self.cost(c)[0]),
                    feasible=bool(self.feasible(c)[0]), min_sinr_db=float(10 * np.log10(s.min())),
                    sinr_db=(10 * np.log10(s)).round(2).tolist())


def parse_levels(levels_dbm):
    """รับลิสต์ dBm และอนุญาต 'off' / null = ปิด sector (p = 0)"""
    w = [0.0 if (v is None or str(v).lower() == "off") else float(dbm_to_w(float(v))) for v in levels_dbm]
    return np.array(sorted(w))


def build_problem(cfg, net):
    pc = cfg["problem"]
    if pc.get("power_levels_w"):
        levels = np.array(sorted(float(v) for v in pc["power_levels_w"]))
    else:
        levels = parse_levels(pc["power_levels_dbm"])
    per_level = OBJECTIVES.get_or_raise(pc.get("objective", "energy"))(levels, pc.get("energy_model") or {})
    return PowerControlProblem(
        gain=net.gain, serving=net.serving, levels_w=levels,
        noise_w=float(net.meta.get("noise_w") or noise_w(cfg["channel"])),   # compute_channel เลือกที่มา (ns-3 / Python)
        sinr_target=10 ** (float(pc["sinr_target_db"]) / 10),
        level_cost=np.tile(per_level, (net.n_sectors, 1)),
        meta=dict(objective=pc.get("objective", "energy"), noise_source=net.meta.get("noise_source", "python")))
