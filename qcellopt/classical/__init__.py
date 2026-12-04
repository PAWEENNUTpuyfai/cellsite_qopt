"""วิธีดั้งเดิม (baseline) สำหรับเปรียบเทียบ

ระดับโจทย์จริง (ไม่ผ่าน QUBO):
    brute_force : ไล่ทุกแบบ L^n  -> คำตอบอ้างอิงที่ถูกแน่นอน (โจทย์เล็ก)
    milp        : Mixed-Integer LP (scipy/HiGHS) -> คำตอบที่ดีที่สุดจริงสำหรับโจทย์ใหญ่
    max_power   : ทุก sector ส่งเต็มกำลัง (การตั้งค่าที่ใช้ทั่วไป)
    greedy      : เริ่มจากเต็มกำลัง แล้วลดทีละขั้นตราบที่ยังผ่าน SINR
ระดับ QUBO (ใช้ QUBO เดียวกับควอนตัม เพื่อเทียบอย่างยุติธรรม):
    sa_qubo     : simulated annealing บน QUBO
"""
import time
from dataclasses import dataclass, field

import numpy as np

from ..utils import Registry

BASELINES = Registry("classical.methods")


@dataclass
class Solution:
    method: str
    choice: list = None
    cost: float = None
    feasible: bool = False
    time_s: float = 0.0
    info: dict = field(default_factory=dict)


def run_baseline(name, problem, ccfg, ctx):
    fn = BASELINES.get_or_raise(name)
    t0 = time.perf_counter()
    sol = fn(problem, ccfg.get(name) or {}, ctx)
    sol.time_s = time.perf_counter() - t0
    sol.method = name
    return sol


def _finish(problem, choice, **info):
    if choice is None:
        return Solution("", None, None, False, info=info)
    ev = problem.evaluate(choice)
    return Solution("", ev["choice"], ev["cost"], ev["feasible"], info={**info, "min_sinr_db": ev["min_sinr_db"]})


@BASELINES.register("brute_force", needs_qubo=False)
def brute_force(problem, mc, ctx):
    n, L = problem.n_sectors, problem.n_levels
    M = L ** n
    if M > float(mc.get("max_states", 2e6)):
        return Solution("", info={"skipped": f"L^n = {M} เกิน max_states"})
    radix = L ** np.arange(n - 1, -1, -1)
    best_c, best, n_feas = np.inf, None, 0
    for s in range(0, M, 1 << 16):
        idx = np.arange(s, min(M, s + (1 << 16)))
        ch = (idx[:, None] // radix) % L
        feas = problem.feasible(ch)
        n_feas += int(feas.sum())
        if feas.any():
            c = np.where(feas, problem.cost(ch), np.inf)
            j = int(np.argmin(c))
            if c[j] < best_c:
                best_c, best = c[j], ch[j]
    return _finish(problem, best, n_states=M, n_feasible=n_feas)


@BASELINES.register("milp", needs_qubo=False)
def milp(problem, mc, ctx):
    from scipy.optimize import Bounds, LinearConstraint, milp as sp_milp
    n, L = problem.n_sectors, problem.n_levels
    C, b, scale = problem.constraints()
    A_eq = np.kron(np.eye(n), np.ones(L))                               # Σ_k x_ik = 1
    A_in = np.kron(C / scale[:, None], problem.levels_w[None, :])       # h_u / scale ≥ 0
    res = sp_milp(problem.level_cost.ravel(),
                  constraints=[LinearConstraint(A_eq, 1, 1), LinearConstraint(A_in, -b / scale, np.inf)],
                  integrality=np.ones(n * L), bounds=Bounds(0, 1),
                  options={"time_limit": float(mc.get("time_limit_s", 60))})
    if res.x is None:
        return Solution("", info={"status": int(res.status), "message": res.message})
    return _finish(problem, res.x.reshape(n, L).argmax(1), status=int(res.status), message=res.message)


@BASELINES.register("max_power", needs_qubo=False)
def max_power(problem, mc, ctx):
    return _finish(problem, np.full(problem.n_sectors, problem.n_levels - 1))


@BASELINES.register("greedy", needs_qubo=False)
def greedy(problem, mc, ctx):
    ch = np.full(problem.n_sectors, problem.n_levels - 1)
    if not problem.feasible(ch)[0]:
        return _finish(problem, ch, note="เต็มกำลังก็ไม่ผ่าน SINR")
    while True:
        cands = []
        for i in np.flatnonzero(ch > 0):
            c2 = ch.copy()
            c2[i] -= 1
            cands.append(c2)
        if not cands:
            break
        cands = np.array(cands)
        ok = problem.feasible(cands)
        if not ok.any():
            break
        ch = cands[ok][np.argmin(problem.cost(cands[ok]))]
    return _finish(problem, ch)


@BASELINES.register("sa_qubo", needs_qubo=True)
def sa_qubo(problem, mc, ctx):
    """SA แบบ single-flip บน QUBO (หลายรอบพร้อมกันแบบ vectorized)"""
    qubo, enc = ctx["qubo"], ctx["encoding"]
    rng = np.random.default_rng(int(mc.get("seed", 0)))
    Q = qubo.matrix()
    N, R, sweeps = qubo.n, int(mc.get("runs", 20)), int(mc.get("sweeps", 2000))
    diag = np.diag(Q).copy()
    T0 = mc.get("T0") or 0.5 * float(np.mean(np.abs(diag) + 2 * np.abs(Q - np.diag(diag)).sum(1)))
    T1 = mc.get("T1") or T0 * 1e-3
    X = rng.integers(0, 2, (R, N)).astype(float)
    for t in range(sweeps):
        T = T0 * (T1 / T0) ** (t / max(sweeps - 1, 1))
        for i in rng.permutation(N):
            d = (1 - 2 * X[:, i]) * (diag[i] + 2 * (X @ Q[:, i] - diag[i] * X[:, i]))
            acc = (d <= 0) | (rng.random(R) < np.exp(-np.maximum(d, 0) / T))
            X[acc, i] = 1 - X[acc, i]
    vals = qubo.values(X)
    chs = enc.decode_batch(X.astype(np.int8))
    valid = np.all(chs >= 0, axis=1)
    cost = np.full(R, np.inf)
    feas = np.zeros(R, bool)
    if valid.any():
        feas[valid] = problem.feasible(chs[valid])
        cost[valid] = np.where(feas[valid], problem.cost(chs[valid]), np.inf)
    ref = ctx.get("reference_cost")
    info = dict(runs=R, sweeps=sweeps, T0=T0, T1=T1, best_qubo_value=float(vals.min()),
                frac_valid=float(valid.mean()), frac_feasible=float(feas.mean()))
    if ref is not None:
        info["frac_optimal"] = float(np.mean(cost <= ref + 1e-6))
    if not feas.any():
        return _finish(problem, None, **info)
    return _finish(problem, chs[int(np.argmin(cost))], **info)
