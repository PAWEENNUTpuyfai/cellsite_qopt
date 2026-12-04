"""แบบจำลอง QUBO:  f(x) = Σ_i a_i x_i + Σ_{i<j} q_ij x_i x_j + c ,  x ∈ {0,1}^N
และการแปลงเป็น Ising  H(z) = Σ h_i Z_i + Σ J_ij Z_i Z_j + offset  ด้วย x = (1 - z)/2
"""
from collections import defaultdict

import numpy as np

from .utils import bits_from_index


class QUBO:
    def __init__(self):
        self.n = 0
        self.labels = []
        self.lin = defaultdict(float)
        self.quad = defaultdict(float)
        self.const = 0.0

    # ---------- สร้าง ----------
    def new_vars(self, labels):
        start = self.n
        self.labels += list(labels)
        self.n = len(self.labels)
        return list(range(start, self.n))

    def add_linear(self, i, v):
        self.lin[i] += v

    def add_quadratic(self, i, j, v):
        if i == j:
            self.lin[i] += v          # x² = x
        else:
            self.quad[(min(i, j), max(i, j))] += v

    def add_affine(self, coeffs, b, w=1.0):
        """w · (Σ a_q x_q + b)"""
        for q, a in coeffs.items():
            self.lin[q] += w * a
        self.const += w * b

    def add_affine_square(self, coeffs, b, w=1.0):
        """w · (Σ a_q x_q + b)²"""
        items = list(coeffs.items())
        for t, (q, a) in enumerate(items):
            self.lin[q] += w * (a * a + 2 * a * b)
            for q2, a2 in items[t + 1:]:
                self.add_quadratic(q, q2, 2 * w * a * a2)
        self.const += w * b * b

    # ---------- คำนวณ ----------
    def matrix(self):
        """Q สมมาตร โดย f(x) = xᵀ Q x + const (เส้นทแยง = พจน์เชิงเส้น)"""
        Q = np.zeros((self.n, self.n))
        for i, a in self.lin.items():
            Q[i, i] += a
        for (i, j), q in self.quad.items():
            Q[i, j] += q / 2
            Q[j, i] += q / 2
        return Q

    def values(self, X, chunk=1 << 16):
        X = np.atleast_2d(X)
        Q = self.matrix()
        out = np.empty(len(X))
        for s in range(0, len(X), chunk):
            Xc = X[s:s + chunk].astype(float)
            out[s:s + chunk] = np.einsum("bi,ij,bj->b", Xc, Q, Xc) + self.const
        return out

    def value(self, x):
        return float(self.values(np.asarray(x)[None])[0])

    def all_values(self, max_qubits=24):
        """ค่าของทุก bitstring เรียงตาม index แบบ little-endian (index = Σ x_v 2^v)"""
        if self.n > max_qubits:
            raise ValueError(f"QUBO มี {self.n} คิวบิต เกิน max_qubits={max_qubits} สำหรับการไล่ทุกแบบ")
        out = np.empty(1 << self.n)
        step = 1 << 16
        for s in range(0, 1 << self.n, step):
            idx = np.arange(s, min(s + step, 1 << self.n))
            out[idx] = self.values(bits_from_index(idx, self.n))
        return out

    def exact_minimum(self, max_qubits=24):
        v = self.all_values(max_qubits)
        i = int(np.argmin(v))
        return bits_from_index([i], self.n)[0], float(v[i]), v

    def to_ising(self):
        h = np.zeros(self.n)
        J = {}
        off = self.const
        for i, a in self.lin.items():
            off += a / 2
            h[i] -= a / 2
        for (i, j), q in self.quad.items():
            if abs(q) < 1e-15:
                continue
            off += q / 4
            h[i] -= q / 4
            h[j] -= q / 4
            J[(i, j)] = J.get((i, j), 0.0) + q / 4
        return h, J, off

    def stats(self):
        nz = [abs(v) for v in list(self.lin.values()) + list(self.quad.values()) if abs(v) > 1e-15]
        return dict(n_qubits=self.n, n_linear=sum(abs(v) > 1e-15 for v in self.lin.values()),
                    n_quadratic=sum(abs(v) > 1e-15 for v in self.quad.values()),
                    density=(2 * len(self.quad) / (self.n * (self.n - 1))) if self.n > 1 else 0.0,
                    max_abs_coef=max(nz) if nz else 0.0, min_abs_coef=min(nz) if nz else 0.0)
