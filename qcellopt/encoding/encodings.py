"""วิธี encode ระดับกำลังส่งของแต่ละ sector (L ระดับ) ลงบนคิวบิต

| ชื่อ     | คิวบิต/sector | สถานะที่ถูกต้อง           | ค่าระดับ (เช่น p_i) ในรูปเชิงเส้นของบิต | penalty ความถูกต้อง |
|---------|--------------|--------------------------|-------------------------------------|-------------------|
| one_hot | L            | มีบิตเป็น 1 หนึ่งตัว         | ตรงทุกค่า: Σ v_k x_k                 | A(1-Σx)²          |
| unary   | L-1          | 1..10..0 (thermometer)   | ตรงทุกค่า: v_0 + Σ (v_{b+1}-v_b) x_b | A Σ x_{b+1}(1-x_b) |
| binary  | ⌈log2 L⌉     | รหัส k < L                | ตรงเมื่อ v เป็นเชิงเส้นใน k ไม่เช่นนั้นประมาณด้วย least squares | ลงโทษรหัสเกิน |

unary เทียบเท่า domain-wall encoding (Chancellor 2019) — เรียกด้วยชื่อ domain_wall ก็ได้ (คลาส DomainWall)
คิวบิตของ sector i อยู่ติดกันที่ [i*w, (i+1)*w)  บิต b ภายใน sector: x[i*w + b]
"""
import math
import warnings

import numpy as np

from ..utils import Registry

ENCODINGS = Registry("encoding.name")


class Encoding:
    name = "base"
    supports_xy = False     # ใช้ XY mixer (คงจำนวนบิต 1 ต่อกลุ่ม) ได้หรือไม่

    def __init__(self, n_sectors, n_levels, cfg=None):
        self.n, self.L, self.cfg = n_sectors, n_levels, cfg or {}
        self.w = self.width(n_levels)
        self.info = {}

    @staticmethod
    def width(L):
        raise NotImplementedError

    @property
    def n_qubits(self):
        return self.n * self.w

    def sector_qubits(self, i):
        return list(range(i * self.w, (i + 1) * self.w))

    def labels(self):
        return [f"s{i}.b{b}" for i in range(self.n) for b in range(self.w)]

    # เมธอดที่แต่ละ encoding ต้องมี
    def value_affine(self, i, values):
        """คืน (coeffs{qubit: a}, const) โดย Σ a x + const = values[k] เมื่อ sector i อยู่ที่ระดับ k"""
        raise NotImplementedError

    def add_validity_penalty(self, qubo, i, weight):
        raise NotImplementedError

    def encode_sector(self, k):
        raise NotImplementedError

    def decode_sector_batch(self, Xs):
        """Xs (M, w) -> ระดับ k (M,) หรือ -1 ถ้าไม่ใช่สถานะที่ถูกต้อง"""
        raise NotImplementedError

    # ใช้ร่วมกัน
    def encode(self, choice):
        return np.concatenate([self.encode_sector(int(k)) for k in choice]).astype(np.int8)

    def decode_batch(self, X):
        X = np.atleast_2d(X)[:, : self.n_qubits].reshape(-1, self.n, self.w)
        return np.stack([self.decode_sector_batch(X[:, i, :]) for i in range(self.n)], axis=1)

    def decode(self, x):
        c = self.decode_batch(np.asarray(x)[None])[0]
        return None if np.any(c < 0) else c


@ENCODINGS.register("one_hot")
class OneHot(Encoding):
    name = "one_hot"
    supports_xy = True

    @staticmethod
    def width(L):
        return L

    def labels(self):
        return [f"x[s{i},k{k}]" for i in range(self.n) for k in range(self.L)]

    def value_affine(self, i, values):
        return {q: float(v) for q, v in zip(self.sector_qubits(i), values)}, 0.0

    def add_validity_penalty(self, qubo, i, weight):
        qubo.add_affine_square({q: 1.0 for q in self.sector_qubits(i)}, -1.0, weight)

    def encode_sector(self, k):
        x = np.zeros(self.L, np.int8)
        x[k] = 1
        return x

    def decode_sector_batch(self, Xs):
        return np.where(Xs.sum(1) == 1, Xs.argmax(1), -1)


@ENCODINGS.register("unary")
class Unary(Encoding):
    name = "unary"

    @staticmethod
    def width(L):
        return max(L - 1, 1)

    def value_affine(self, i, values):
        v = np.asarray(values, float)
        qs = self.sector_qubits(i)
        if self.L == 1:
            return {qs[0]: 0.0}, float(v[0])
        return {q: float(v[b + 1] - v[b]) for b, q in enumerate(qs)}, float(v[0])

    def add_validity_penalty(self, qubo, i, weight):
        qs = self.sector_qubits(i)
        for a, b in zip(qs[:-1], qs[1:]):          # ห้าม x_a = 0, x_b = 1
            qubo.add_linear(b, weight)
            qubo.add_quadratic(a, b, -weight)

    def encode_sector(self, k):
        return (np.arange(self.w) < k).astype(np.int8)

    def decode_sector_batch(self, Xs):
        mono = np.all(Xs[:, :-1] >= Xs[:, 1:], axis=1) if self.w > 1 else np.ones(len(Xs), bool)
        k = Xs.sum(1)
        return np.where(mono & (k < self.L), k, -1)


@ENCODINGS.register("domain_wall")
class DomainWall(Unary):
    """domain-wall encoding (Chancellor 2019): L-1 คิวบิตต่อ sector  ระดับ k = ตำแหน่งของ "กำแพง" 1→0
    ทางคณิตศาสตร์เหมือน unary ทุกอย่าง (สถานะ 1..10..0, penalty A·x_{b+1}(1-x_b)) แยกชื่อไว้ให้ผลอ่านตรงกับงานวิจัย"""
    name = "domain_wall"


@ENCODINGS.register("binary")
class Binary(Encoding):
    name = "binary"

    @staticmethod
    def width(L):
        return max(1, math.ceil(math.log2(L)))

    def _code_bits(self):
        return ((np.arange(self.L)[:, None] >> np.arange(self.w)) & 1).astype(float)

    def value_affine(self, i, values):
        """least squares:  values[k] ≈ c + Σ_b w_b bit_b(k)  (ตรงเมื่อ values เป็นเชิงเส้นใน k)"""
        v = np.asarray(values, float)
        A = np.c_[np.ones(self.L), self._code_bits()]
        sol, *_ = np.linalg.lstsq(A, v, rcond=None)
        err = float(np.max(np.abs(A @ sol - v))) if self.L else 0.0
        if err > 1e-9 * max(1.0, np.abs(v).max()):
            self.info["max_fit_error"] = max(self.info.get("max_fit_error", 0.0), err)
            if not self.info.get("_warned"):
                warnings.warn("binary encoding: ระดับไม่เป็นเชิงเส้นใน k จึงประมาณค่า (ดู encoding_info.max_fit_error)"
                              " — ถ้าต้องการให้ตรง ใช้ problem.power_levels_w ที่ห่างเท่ากัน หรือใช้ one_hot/unary")
                self.info["_warned"] = True
        return {q: float(wb) for q, wb in zip(self.sector_qubits(i), sol[1:])}, float(sol[0])

    def add_validity_penalty(self, qubo, i, weight):
        invalid = list(range(self.L, 1 << self.w))
        if not invalid:
            return
        qs = self.sector_qubits(i)
        if self.w <= 2:   # indicator ของรหัส = ผลคูณของ (x หรือ 1-x) -> ไม่เกินกำลังสอง
            for code in invalid:
                terms = [(0.0, 1.0) if (code >> b) & 1 else (1.0, -1.0) for b in range(self.w)]
                if self.w == 1:
                    (a0, b0), = terms
                    qubo.const += weight * a0
                    qubo.add_linear(qs[0], weight * b0)
                else:
                    (a0, b0), (a1, b1) = terms
                    qubo.const += weight * a0 * a1
                    qubo.add_linear(qs[0], weight * a1 * b0)
                    qubo.add_linear(qs[1], weight * a0 * b1)
                    qubo.add_quadratic(qs[0], qs[1], weight * b0 * b1)
        else:             # ไม่ตรงทุกกรณี: unbalanced penalty บน  h = (L-1) - k ≥ 0
            self.info["validity_penalty"] = "approx_unbalanced"
            s = float(self.L - 1)
            coeffs = {q: -(2 ** b) / s for b, q in enumerate(qs)}
            qubo.add_affine(coeffs, 1.0, -weight)
            qubo.add_affine_square(coeffs, 1.0, weight)

    def encode_sector(self, k):
        return ((k >> np.arange(self.w)) & 1).astype(np.int8)

    def decode_sector_batch(self, Xs):
        k = (Xs.astype(np.int64) << np.arange(self.w)).sum(1)
        return np.where(k < self.L, k, -1)
