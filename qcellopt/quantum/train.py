"""หาค่าพารามิเตอร์ของวงจร (γ, β หรือมุมของ HEA) ด้วยตัว optimize แบบ classical

objective = expectation : E[f(x)] ของ QUBO
            cvar        : ค่าเฉลี่ยของ α ส่วนที่ดีที่สุด (CVaR, Barkoutsos et al. 2020) เหมาะกับการวัดแบบ shot
optimizer = COBYLA | Nelder-Mead | Powell | L-BFGS-B (scipy)  หรือ SPSA (เหมาะกับเครื่องจริง/มี noise)
"""
import numpy as np

from ..utils import bits_from_index


class CostEvaluator:
    """ค่า QUBO ของ index สถานะ (cache ทุกค่าเมื่อคิวบิตไม่มาก)"""

    def __init__(self, qubo, cache_max_qubits=22):
        self.qubo = qubo
        self.table = qubo.all_values() if qubo.n <= cache_max_qubits else None

    def __call__(self, idx):
        if self.table is not None:
            return self.table[idx]
        return self.qubo.values(bits_from_index(idx, self.qubo.n))


def cvar(costs, weights, alpha):
    o = np.argsort(costs)
    c, w = costs[o], weights[o] / weights.sum()
    prev = np.cumsum(w) - w
    take = np.clip(alpha - prev, 0, w)
    return float((take * c).sum() / alpha)


def spsa(f, x0, maxiter, rng, a=0.2, c=0.1, alpha=0.602, gamma=0.101):
    x = np.array(x0, float)
    A = 0.1 * maxiter
    for k in range(maxiter):
        ak, ck = a / (k + 1 + A) ** alpha, c / (k + 1) ** gamma
        d = rng.choice([-1.0, 1.0], size=len(x))
        x -= ak * (f(x + ck * d) - f(x - ck * d)) / (2 * ck) * d
    return x, f(x), 2 * maxiter + 1


def train(ansatz, backend, evaluator, tcfg, starts, rng):
    shots = int(tcfg.get("shots", 2048))
    obj = tcfg.get("objective", "expectation")
    alpha = float(tcfg.get("cvar_alpha", 0.2))
    nfev = [0]

    def f(theta):
        nfev[0] += 1
        idx, w = backend.distribution(ansatz, theta, shots)
        c = evaluator(idx)
        return float(w @ c / w.sum()) if obj == "expectation" else cvar(c, w, alpha)

    method = tcfg.get("optimizer", "COBYLA")
    maxiter = int(tcfg.get("maxiter", 300))
    best_x, best_f, per_start = None, np.inf, []
    for x0 in starts:
        if method.upper() == "SPSA":
            x, fx, _ = spsa(f, x0, maxiter, rng)
        else:
            from scipy.optimize import minimize
            r = minimize(f, x0, method=method, options={"maxiter": maxiter})
            x, fx = r.x, float(r.fun)
        per_start.append(fx)
        if fx < best_f:
            best_x, best_f = np.array(x), fx
    return best_x, best_f, dict(nfev=nfev[0], n_starts=len(starts), start_values=per_start,
                                objective=obj, optimizer=method)
