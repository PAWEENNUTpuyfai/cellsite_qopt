"""สร้าง QUBO จากโจทย์ + encoding + วิธีจัดการเงื่อนไข

QUBO = w_obj · Σ_i (cost_i(k_i) - min cost_i) / D          (objective normalize เป็น [0, 1])
     + A · Σ_i validity_i(x)                                 (ให้ bit เป็นรหัสที่ถูกต้อง)
     + Σ_u penalty( h_u / scale_u ≥ 0 )                      (SINR ทุกจุดทดสอบ)
"""
from collections import defaultdict

from ..qubo import QUBO
from .encodings import ENCODINGS, Encoding
from .penalties import CONSTRAINT_METHODS


def build_qubo(problem, ecfg):
    enc = ENCODINGS.get_or_raise(ecfg.get("name", "one_hot"))(problem.n_sectors, problem.n_levels,
                                                              ecfg.get(ecfg.get("name", "one_hot")))
    qubo = QUBO()
    qubo.new_vars(enc.labels())

    # 1) objective
    w_obj = float(ecfg.get("objective_weight", 1.0))
    lc = problem.level_cost
    lo = lc.min(1)
    D = problem.cost_range()
    for i in range(problem.n_sectors):
        coeffs, c0 = enc.value_affine(i, (lc[i] - lo[i]) / D)
        qubo.add_affine(coeffs, c0, w_obj)

    # 2) validity ของ encoding
    A = float(ecfg.get("validity_weight", 2.0))
    for i in range(problem.n_sectors):
        enc.add_validity_penalty(qubo, i, A)

    # 3) เงื่อนไข SINR
    method = ecfg.get("constraint_method", "unbalanced")
    pen = CONSTRAINT_METHODS.get_or_raise(method)
    C, b, scale = problem.constraints()
    p_aff = [enc.value_affine(j, problem.levels_w) for j in range(problem.n_sectors)]
    n_slack = 0
    for u in range(problem.n_ues):
        coeffs, const = defaultdict(float), b[u]
        for j in range(problem.n_sectors):
            if C[u, j] == 0:
                continue
            cj, c0 = p_aff[j]
            for q, a in cj.items():
                coeffs[q] += C[u, j] * a
            const += C[u, j] * c0
        coeffs = {q: a / scale[u] for q, a in coeffs.items()}
        n_slack += pen(qubo, coeffs, const / scale[u], ecfg, f"u{u}")

    info = dict(qubo.stats(), encoding=enc.name, constraint_method=method,
                n_encoding_qubits=enc.n_qubits, n_slack_qubits=n_slack,
                qubits_per_sector=enc.w, objective_weight=w_obj, validity_weight=A,
                **{k: v for k, v in enc.info.items() if not k.startswith("_")})
    return qubo, enc, info
