"""Ansatz (รูปแบบวงจร) ที่เลือกได้

qaoa : ชั้นต้นทุน exp(-iγ H_C) สลับกับชั้นผสม (mixer)
       mixer = x        : RX ทุกคิวบิต (มาตรฐาน) เริ่มจาก |+>^N
               xy_ring  : XX+YY ระหว่างคิวบิตข้างเคียงแบบวงแหวนในแต่ละ sector (คง one-hot)
               xy_full  : XX+YY ทุกคู่ใน sector
       init  = auto | plus | w_state   (w_state = 1 ใน L บิตของ sector เป็น 1 ต้องใช้ one_hot)
hea  : hardware-efficient ansatz ของ Qiskit (efficient_su2 / real_amplitudes) ไม่รู้โครงสร้างโจทย์

ทุก ansatz ใช้ข้อตกลง: ตัวแปร x_v อยู่บนคิวบิต v, index สถานะ = Σ x_v 2^v (little-endian แบบ Qiskit)
"""
import numpy as np

from ..utils import Registry, bits_from_index, require

ANSATZE = Registry("quantum.ansatz.name")


def make_ansatz(name, qubo, enc, reps, acfg):
    return ANSATZE.get_or_raise(name)(qubo, enc, int(reps), acfg.get(name) or {})


# ------------------------------------------------------------------ helper: numpy statevector
def _apply_1q(psi, q, N, U):
    ax = N - 1 - q
    psi = np.moveaxis(psi, ax, 0)
    psi = np.tensordot(U, psi, axes=([1], [0]))
    return np.moveaxis(psi, 0, ax)


def _apply_xy(psi, a, b, beta, N):
    psi = np.moveaxis(psi, [N - 1 - a, N - 1 - b], [0, 1]).copy()
    a01, a10 = psi[0, 1].copy(), psi[1, 0].copy()
    c, s = np.cos(beta), -1j * np.sin(beta)
    psi[0, 1], psi[1, 0] = c * a01 + s * a10, s * a01 + c * a10
    return np.moveaxis(psi, [0, 1], [N - 1 - a, N - 1 - b])


def xy_pairs(qubits, kind):
    L = len(qubits)
    if L < 2:
        return []
    if kind == "xy_full":
        return [(qubits[a], qubits[b]) for a in range(L) for b in range(a + 1, L)]
    return [(qubits[k], qubits[(k + 1) % L]) for k in range(L if L > 2 else 1)]


def interpolate_params(prev, p):
    """INTERP (Zhou et al. 2020): ขยาย γ, β จาก p-1 (หรือจำนวนชั้นใดก็ได้) เป็น p ชั้น"""
    q = len(prev) // 2
    g0, b0 = np.asarray(prev[:q]), np.asarray(prev[q:])
    xo = np.linspace(0, 1, q) if q > 1 else np.array([0.5])
    xs = np.linspace(0, 1, p)
    return np.concatenate([np.interp(xs, xo, g0), np.interp(xs, xo, b0)])


@ANSATZE.register("qaoa")
class QAOAAnsatz:
    supports_numpy = True

    def __init__(self, qubo, enc, reps, cfg):
        self.qubo, self.enc, self.p, self.cfg = qubo, enc, reps, cfg
        self.N = qubo.n
        self.h, self.J, self.offset = qubo.to_ising()
        sc = cfg.get("cost_scale", "auto")
        if sc == "auto":
            m = max(np.abs(self.h).max(initial=0), max((abs(v) for v in self.J.values()), default=0))
            self.scale = float(m) or 1.0
        else:
            self.scale = float(sc or 1.0)
        self.mixer = cfg.get("mixer", "x")
        init = cfg.get("init", "auto")
        self.init = ("w_state" if self.mixer.startswith("xy") else "plus") if init == "auto" else init
        if (self.mixer.startswith("xy") or self.init == "w_state") and not enc.supports_xy:
            raise ValueError(f"mixer={self.mixer} / init={self.init} ใช้ได้กับ encoding ที่รองรับ XY "
                             f"(one_hot) เท่านั้น แต่ตอนนี้เป็น {enc.name}")
        self.groups = [enc.sector_qubits(i) for i in range(enc.n)] if (
            self.mixer.startswith("xy") or self.init == "w_state") else []
        in_group = {q for g in self.groups for q in g}
        self.free_qubits = [q for q in range(self.N) if q not in in_group]
        self._diag = None
        self._psi0 = None

    @property
    def n_params(self):
        return 2 * self.p

    def initial_params(self, rng):
        return np.concatenate([rng.uniform(0, float(self.cfg.get("gamma_init_max", np.pi)), self.p),
                               rng.uniform(0, float(self.cfg.get("beta_init_max", np.pi / 2)), self.p)])

    def warm_start_from(self, prev):
        """จุดเริ่มจากผลของ p ก่อนหน้า: INTERP และเติมชั้นศูนย์ (ได้ค่าเท่าเดิมแน่นอน ทำให้ p ใหม่ไม่แย่กว่าเดิม)"""
        if prev is None or len(prev) % 2 or len(prev) // 2 >= self.p:
            return []
        q = len(prev) // 2
        pad = np.concatenate([prev[:q], np.zeros(self.p - q), prev[q:], np.zeros(self.p - q)])
        return [interpolate_params(prev, self.p), pad]

    # ---------- วงจร Qiskit ----------
    def circuit(self, params, measure=True):
        qiskit = require("qiskit", "สร้างวงจรควอนตัม")
        from qiskit.circuit.library import StatePreparation, XXPlusYYGate
        g, b = params[: self.p], params[self.p:]
        qc = qiskit.QuantumCircuit(self.N)
        if self.init == "w_state":
            for grp in self.groups:
                L = len(grp)
                w = np.zeros(2 ** L)
                w[[1 << k for k in range(L)]] = 1 / np.sqrt(L)
                qc.append(StatePreparation(w), grp)
            if self.free_qubits:
                qc.h(self.free_qubits)
        else:
            qc.h(range(self.N))
        for l in range(self.p):
            gm = g[l] / self.scale
            for i in range(self.N):
                if abs(self.h[i]) > 1e-12:
                    qc.rz(2 * gm * self.h[i], i)
            for (i, j), v in self.J.items():
                qc.rzz(2 * gm * v, i, j)
            if self.mixer.startswith("xy"):
                for grp in self.groups:
                    for a, c in xy_pairs(grp, self.mixer):
                        qc.append(XXPlusYYGate(2 * b[l]), [a, c])
                if self.free_qubits:          # เช่น slack qubit ใช้ X mixer
                    qc.rx(2 * b[l], self.free_qubits)
            else:
                qc.rx(2 * b[l], range(self.N))
        if measure:
            qc.measure_all()
        return qc

    # ---------- จำลองเร็วด้วย numpy (ไม่ต้องใช้ Qiskit) ----------
    def diag(self):
        if self._diag is None:
            self._diag = (self.qubo.all_values() - self.offset) / self.scale
        return self._diag

    def initial_state(self):
        if self._psi0 is None:
            N = self.N
            if self.init == "w_state":
                X = bits_from_index(np.arange(1 << N), N)
                amp = np.ones(1 << N)
                for grp in self.groups:
                    amp *= (X[:, grp].sum(1) == 1) / np.sqrt(len(grp))
                amp *= (1 / np.sqrt(2)) ** len(self.free_qubits)
                self._psi0 = amp.astype(complex)
            else:
                self._psi0 = np.full(1 << N, 1 / np.sqrt(1 << N), complex)
        return self._psi0

    def numpy_state(self, params):
        N = self.N
        g, b = params[: self.p], params[self.p:]
        d = self.diag()
        psi = self.initial_state().copy()
        for l in range(self.p):
            psi = np.exp(-1j * g[l] * d) * psi
            t = psi.reshape([2] * N)
            rx = np.array([[np.cos(b[l]), -1j * np.sin(b[l])], [-1j * np.sin(b[l]), np.cos(b[l])]])
            if self.mixer.startswith("xy"):
                for grp in self.groups:
                    for a, c in xy_pairs(grp, self.mixer):
                        t = _apply_xy(t, a, c, b[l], N)
                for q in self.free_qubits:
                    t = _apply_1q(t, q, N, rx)
            else:
                for q in range(N):
                    t = _apply_1q(t, q, N, rx)
            psi = t.reshape(-1)
        return psi

    def numpy_probs(self, params):
        return np.abs(self.numpy_state(params)) ** 2


@ANSATZE.register("hea")
class HEAAnsatz:
    supports_numpy = False

    def __init__(self, qubo, enc, reps, cfg):
        qiskit = require("qiskit", "สร้าง hardware-efficient ansatz")
        lib = qiskit.circuit.library
        self.N, self.p, self.cfg = qubo.n, reps, cfg
        form = cfg.get("form", "efficient_su2")
        ent = cfg.get("entanglement", "linear")
        fn = getattr(lib, form, None)
        if fn is None:   # Qiskit รุ่นเก่า: ใช้คลาส EfficientSU2 / RealAmplitudes
            fn = getattr(lib, "".join(w.capitalize() for w in form.split("_")).replace("Su2", "SU2"))
        self.template = fn(self.N, reps=reps, entanglement=ent)
        if cfg.get("init", "plus") == "plus":
            pre = qiskit.QuantumCircuit(self.N)
            pre.h(range(self.N))
            self.template = pre.compose(self.template)
        self.n_params = self.template.num_parameters

    def initial_params(self, rng):
        return rng.uniform(-np.pi, np.pi, self.n_params) * float(self.cfg.get("init_scale", 0.1))

    def warm_start_from(self, prev):
        return []

    def circuit(self, params, measure=True):
        qc = self.template.assign_parameters(np.asarray(params, float))
        if measure:
            qc.measure_all()
        return qc
