"""ที่รันวงจร (backend) — ทุกตัวคืนการแจกแจงในรูป (indices, weights) ของสถานะฐานแบบ little-endian

numpy       : statevector ด้วย numpy (เฉพาะ qaoa) เร็วสุด ใช้หา γ, β     — ไม่ต้องติดตั้ง Qiskit
statevector : qiskit.quantum_info.Statevector (exact ทุก ansatz)
aer         : qiskit-aer AerSimulator นับ shot, ใส่ noise model จาก fake backend ของ IBM ได้
ibm         : เครื่องจริง IBM Quantum ผ่าน qiskit-ibm-runtime SamplerV2  (ต้องตั้ง token — ดู docs/TODO_TO_RUN.md)
"""
import os

import numpy as np

from ..utils import NotConfigured, Registry, require

BACKENDS = Registry("quantum backend")


def make_backend(name, qcfg, n_qubits, seed=0):
    return BACKENDS.get_or_raise(name)((qcfg.get("backends") or {}).get(name) or {}, n_qubits, seed)


def counts_to_dist(counts):
    """counts ของ Qiskit ('q_{N-1}...q_0') -> (index, weight)  index = int(bitstring, 2)"""
    idx = np.array([int(k.replace(" ", ""), 2) for k in counts], dtype=np.int64)
    return idx, np.array(list(counts.values()), float)


def load_fake_backend(name):
    fp = require("qiskit_ibm_runtime.fake_provider", "ใช้ fake backend ของ IBM (noise model / นับเกต)")
    if not hasattr(fp, name):
        raise ValueError(f"ไม่พบ fake backend '{name}' ใน qiskit_ibm_runtime.fake_provider")
    return getattr(fp, name)()


@BACKENDS.register("numpy")
class NumpyBackend:
    exact = True

    def __init__(self, bc, n_qubits, seed):
        if n_qubits > int(bc.get("max_qubits", 24)):
            raise ValueError(f"numpy backend: {n_qubits} คิวบิต เกิน max_qubits")

    def distribution(self, ansatz, params, shots=None):
        if not getattr(ansatz, "supports_numpy", False):
            raise ValueError("numpy backend รองรับเฉพาะ qaoa — ใช้ statevector/aer กับ ansatz นี้")
        p = ansatz.numpy_probs(params)
        idx = np.flatnonzero(p > 1e-14)
        return idx, p[idx]


@BACKENDS.register("statevector")
class StatevectorBackend:
    exact = True

    def __init__(self, bc, n_qubits, seed):
        self.qi = require("qiskit.quantum_info", "จำลองแบบ statevector")

    def distribution(self, ansatz, params, shots=None):
        p = self.qi.Statevector(ansatz.circuit(params, measure=False)).probabilities()
        idx = np.flatnonzero(p > 1e-14)
        return idx, p[idx]


@BACKENDS.register("aer")
class AerBackend:
    exact = False

    def __init__(self, bc, n_qubits, seed):
        aer = require("qiskit_aer", "จำลองด้วย Aer")
        self.qiskit = require("qiskit", "transpile วงจร")
        noise = bc.get("noise", "none") or "none"
        opts = dict(seed_simulator=int(bc.get("seed", seed)))
        if bc.get("method"):
            opts["method"] = bc["method"]
        if noise.startswith("fake:"):     # เช่น fake:FakeBrisbane -> noise + coupling map ของเครื่องจริง
            self.sim = aer.AerSimulator.from_backend(load_fake_backend(noise.split(":", 1)[1]), **opts)
        else:
            self.sim = aer.AerSimulator(**opts)
        self.opt_level = int(bc.get("optimization_level", 1))
        self.seed = seed

    def distribution(self, ansatz, params, shots=4096):
        tqc = self.qiskit.transpile(ansatz.circuit(params, measure=True), self.sim,
                                    optimization_level=self.opt_level, seed_transpiler=self.seed)
        return counts_to_dist(self.sim.run(tqc, shots=int(shots)).result().get_counts())


@BACKENDS.register("ibm")
class IBMBackend:
    """เครื่องควอนตัมจริงของ IBM

    TODO ก่อนใช้งาน (ดู docs/TODO_TO_RUN.md):
      1) pip install qiskit-ibm-runtime
      2) ตั้งตัวแปรแวดล้อม QISKIT_IBM_TOKEN (API key จาก quantum.cloud.ibm.com)
         หรือบันทึกบัญชีครั้งเดียว: QiskitRuntimeService.save_account(token=..., instance=...)
      3) ตั้ง quantum.backends.ibm.instance (CRN ของ instance) และ backend_name (หรือ null = least busy)
      4) ตั้ง quantum.backends.ibm.dry_run: false เมื่อพร้อมส่งงานจริง (มีค่าใช้จ่าย/โควตา)
    """
    exact = False

    def __init__(self, bc, n_qubits, seed):
        self.bc, self.seed = bc, seed
        self.rt = require("qiskit_ibm_runtime", "เชื่อมต่อ IBM Quantum")
        from qiskit.transpiler import generate_preset_pass_manager
        token = os.environ.get(bc.get("token_env", "QISKIT_IBM_TOKEN"))
        kw = {"channel": bc.get("channel", "ibm_quantum_platform")}
        if token:
            kw["token"] = token
        if bc.get("instance"):
            kw["instance"] = bc["instance"]
        try:
            self.service = self.rt.QiskitRuntimeService(**kw)
        except Exception as e:
            raise NotConfigured(f"เชื่อมต่อ IBM Quantum ไม่ได้ ({e}) — TODO: ตั้ง token/instance "
                                "ตาม docs/TODO_TO_RUN.md") from e
        name = bc.get("backend_name")
        self.backend = (self.service.backend(name) if name else
                        self.service.least_busy(operational=True, simulator=False, min_num_qubits=n_qubits))
        self.pm = generate_preset_pass_manager(optimization_level=int(bc.get("optimization_level", 3)),
                                               backend=self.backend, seed_transpiler=seed)
        mode = bc.get("mode", "job")
        self._ctx = None
        if mode == "session":
            self._ctx = self.rt.Session(backend=self.backend)
        elif mode == "batch":
            self._ctx = self.rt.Batch(backend=self.backend)
        self.sampler = self.rt.SamplerV2(mode=self._ctx or self.backend)
        if bc.get("dynamical_decoupling", True):
            self.sampler.options.dynamical_decoupling.enable = True
        if bc.get("twirling", False):
            self.sampler.options.twirling.enable_gates = True
        self.job_ids = []

    def distribution(self, ansatz, params, shots=4096):
        if self.bc.get("dry_run", True):
            raise NotConfigured("quantum.backends.ibm.dry_run = true จึงไม่ส่งงานไปเครื่องจริง "
                                "(ตั้งเป็น false เมื่อพร้อม)")
        isa = self.pm.run(ansatz.circuit(params, measure=True))
        job = self.sampler.run([isa], shots=int(shots))
        self.job_ids.append(job.job_id())
        print(f"    [ibm] ส่งงาน {job.job_id()} ไป {self.backend.name} รอผล ...")
        return counts_to_dist(job.result()[0].data.meas.get_counts())

    def close(self):
        if self._ctx is not None:
            self._ctx.close()


def circuit_resources(qc, rcfg, seed=0, pass_manager=None):
    """นับเกต/ความลึก: แบบ logical และหลัง transpile ไปยังเป้าหมาย
    target = basis | fake:<ชื่อ> | ibm (ใช้เครื่องจริงที่เชื่อมต่อใน sample backend) | none"""
    qiskit = require("qiskit", "นับจำนวนเกต")
    qc = qc.remove_final_measurements(inplace=False)

    def summarize(c):
        ops = dict(c.count_ops())
        n2 = sum(1 for ins in c.data if ins.operation.num_qubits == 2)
        return dict(depth=c.depth(), n_2q=n2, ops={k: int(v) for k, v in ops.items()}, n_qubits=c.num_qubits)

    out = {"logical": summarize(qc)}
    target = (rcfg or {}).get("target", "basis")
    lvl = int((rcfg or {}).get("optimization_level", 3))
    if target == "basis":
        out["transpiled"] = summarize(qiskit.transpile(qc, basis_gates=["rz", "sx", "x", "cx"],
                                                       optimization_level=lvl, seed_transpiler=seed))
        out["target"] = "basis{rz,sx,x,cx}"
    elif target and target.startswith("fake:"):
        from qiskit.transpiler import generate_preset_pass_manager
        be = load_fake_backend(target.split(":", 1)[1])
        pm = generate_preset_pass_manager(optimization_level=lvl, backend=be, seed_transpiler=seed)
        out["transpiled"] = summarize(pm.run(qc))
        out["target"] = target
    elif target == "ibm":
        if pass_manager is None:
            raise NotConfigured("resources.target = ibm ต้องใช้ quantum.sample.backend = ibm ที่เชื่อมต่อได้")
        out["transpiled"] = summarize(pass_manager.run(qc))
        out["target"] = "ibm"
    return out
