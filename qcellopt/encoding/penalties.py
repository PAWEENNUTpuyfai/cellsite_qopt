"""วิธีแปลงเงื่อนไขอสมการ h ≥ 0 (h เป็นเชิงเส้นในบิต: h = Σ a x + b) เป็น penalty ใน QUBO

unbalanced : -λ1 h + λ2 h²   (Montañez-Barrera et al. 2023) ไม่เพิ่มคิวบิต แต่ไม่ exact ต้องจูน λ
slack      : W (h - s)²,  s = h_max · Σ 2^t s_t / (2^T - 1)  เพิ่ม T คิวบิตต่อเงื่อนไข ใกล้ exact เมื่อ T มากพอ
none       : ไม่ใส่เงื่อนไข (ใช้ทดลอง ablation)
"""
from ..utils import Registry

CONSTRAINT_METHODS = Registry("encoding.constraint_method")


@CONSTRAINT_METHODS.register("unbalanced")
def unbalanced(qubo, coeffs, b, cfg, tag):
    c = cfg.get("unbalanced") or {}
    qubo.add_affine(coeffs, b, -float(c.get("lambda1", 1.0)))
    qubo.add_affine_square(coeffs, b, float(c.get("lambda2", 1.0)))
    return 0


@CONSTRAINT_METHODS.register("slack")
def slack(qubo, coeffs, b, cfg, tag):
    c = cfg.get("slack") or {}
    T = int(c.get("n_bits", 3))
    h_max = b + sum(max(a, 0.0) for a in coeffs.values())
    if h_max <= 0:   # ไม่มีทางผ่านเงื่อนไขนี้ได้ ใส่ penalty ให้ h เข้าใกล้ 0 แทน
        qubo.add_affine_square(coeffs, b, float(c.get("weight", 4.0)))
        return 0
    qs = qubo.new_vars([f"slack[{tag},{t}]" for t in range(T)])
    step = h_max / (2 ** T - 1)
    merged = dict(coeffs)
    for t, q in enumerate(qs):
        merged[q] = -step * 2 ** t
    qubo.add_affine_square(merged, b, float(c.get("weight", 4.0)))
    return T


@CONSTRAINT_METHODS.register("none")
def no_constraint(qubo, coeffs, b, cfg, tag):
    return 0
