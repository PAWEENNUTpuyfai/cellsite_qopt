"""ตัวชี้วัดผลลัพธ์จากการแจกแจงของวงจร (ไม่ว่าจะเป็น probability หรือ shot counts)

p_valid     : ความน่าจะเป็นที่ได้รหัส encoding ที่ถูกต้อง
p_feasible  : ... และผ่าน SINR ทุกจุด
p_optimal   : ... และค่า objective เท่าคำตอบที่ดีที่สุด (จาก brute force / MILP)
best_*      : คำตอบที่ดีที่สุดที่พบในตัวอย่าง (ใช้เมื่อเลือกจากหลาย shot)
gap_norm    : (best - opt) / Σ_i (max - min cost_i)   0 = ได้คำตอบดีที่สุด
approx_ratio: opt / best  (โจทย์ minimize, 1 = ดีที่สุด)
"""
import numpy as np

from .utils import bits_from_index, bitstring


def distribution_metrics(idx, w, qubo, enc, problem, ref_cost, top_k=5):
    w = np.asarray(w, float)
    w = w / w.sum()
    X = bits_from_index(idx, qubo.n)
    qv = qubo.values(X)
    ch = enc.decode_batch(X)
    valid = np.all(ch >= 0, axis=1)
    feas = np.zeros(len(idx), bool)
    cost = np.full(len(idx), np.inf)
    if valid.any():
        feas[valid] = problem.feasible(ch[valid])
        cost[valid] = problem.cost(ch[valid])
    good = feas & np.isfinite(cost)
    out = dict(support=int(len(idx)), expected_qubo=float(w @ qv), p_valid=float(w[valid].sum()),
               p_feasible=float(w[good].sum()))
    if ref_cost is not None:
        out["p_optimal"] = float(w[good & (cost <= ref_cost + 1e-6)].sum())
    if good.any():
        j = np.flatnonzero(good)[np.argmin(cost[good])]
        out.update(best_choice=ch[j].tolist(), best_cost=float(cost[j]))
        if ref_cost is not None:
            out["gap_norm"] = float((cost[j] - ref_cost) / problem.cost_range())
            out["approx_ratio"] = float(ref_cost / cost[j]) if cost[j] > 0 else None
    m = int(np.argmax(w))
    out["most_probable"] = dict(bits=bitstring(X[m]), prob=float(w[m]), qubo=float(qv[m]),
                                choice=ch[m].tolist() if valid[m] else None, feasible=bool(feas[m]))
    top = np.argsort(-w)[:top_k]
    out["top_states"] = [dict(bits=bitstring(X[t]), prob=float(w[t]), qubo=float(qv[t]),
                              choice=ch[t].tolist() if valid[t] else None, feasible=bool(feas[t]),
                              cost=float(cost[t]) if np.isfinite(cost[t]) else None) for t in top]
    return out
