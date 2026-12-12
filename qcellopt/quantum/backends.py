"""ที่รันวงจร (backend) — ทุกตัวคืนการแจกแจงในรูป (indices, weights) ของสถานะฐานแบบ little-endian

numpy       : statevector ด้วย numpy (เฉพาะ qaoa) เร็วสุด ใช้หา γ, β     — ไม่ต้องติดตั้ง Qiskit
statevector : qiskit.quantum_info.Statevector (exact ทุก ansatz)
aer         : qiskit-aer AerSimulator นับ shot, ใส่ noise model จาก fake backend ของ IBM ได้
ibm         : เครื่องจริง IBM Quantum ผ่าน qiskit-ibm-runtime SamplerV2  (ตั้งค่า: python scripts/ibm_quantum.py save)
"""
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from ..utils import NotConfigured, Registry, load_dotenv, require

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


# ---------------------------------------------------------------- IBM Quantum (เครื่องจริง)
def connect_ibm(bc=None):
    """เชื่อมต่อ QiskitRuntimeService — ลำดับหา token/instance:
    config (instance) -> ตัวแปรแวดล้อม/.env (QISKIT_IBM_TOKEN, QISKIT_IBM_INSTANCE) -> บัญชีที่ save_account ไว้"""
    bc = bc or {}
    rt = require("qiskit_ibm_runtime", "เชื่อมต่อ IBM Quantum")
    load_dotenv()
    token = os.environ.get(bc.get("token_env", "QISKIT_IBM_TOKEN"))
    instance = bc.get("instance") or os.environ.get(bc.get("instance_env", "QISKIT_IBM_INSTANCE"))
    kw = {"channel": bc.get("channel", "ibm_quantum_platform")}
    if token:
        kw["token"] = token
    if instance:
        kw["instance"] = instance
    try:
        return rt.QiskitRuntimeService(**kw)
    except Exception as e:
        raise NotConfigured(f"เชื่อมต่อ IBM Quantum ไม่ได้ ({type(e).__name__}: {e}) — ตั้ง QISKIT_IBM_TOKEN ใน .env "
                            "หรือรัน  python scripts/ibm_quantum.py save  (ดู docs/TODO_TO_RUN.md หัวข้อ A)") from e


def pick_ibm_backend(service, name, n_qubits):
    if name:
        return service.backend(name)
    return service.least_busy(operational=True, simulator=False, min_num_qubits=int(n_qubits))


def pub_counts(pub_result):
    """ผลของ SamplerV2 หนึ่ง pub -> counts (รวมทุก classical register)"""
    return pub_result.join_data().get_counts()


class IBMJobCache:
    """จำ job id ตามวงจร ISA + shots + เครื่อง: รันคำสั่งเดิมซ้ำจะดึงผล job เดิม ไม่ส่งงานใหม่
    (ใช้เมื่อคิวนาน/หลุดระหว่างรอ หรือรันซ้ำเพื่อทำรายงาน — ไม่เสียโควตาซ้ำ)"""

    def __init__(self, path):
        self.path = Path(path) if path else None
        if self.path and not self.path.is_absolute():   # อ้างอิงจากโฟลเดอร์โปรเจกต์ ไม่ขึ้นกับ cwd
            self.path = Path(__file__).resolve().parents[2] / self.path
        self.data = {}
        if self.path and self.path.is_file():
            try:
                self.data = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                self.data = {}

    @staticmethod
    def key(isa_circuit, shots, backend_name, options=""):
        qasm3 = require("qiskit.qasm3", "สร้าง key ของ job cache")
        h = hashlib.sha256(f"{backend_name}|{int(shots)}|{options}|{qasm3.dumps(isa_circuit)}".encode("utf-8"))
        return h.hexdigest()[:24]

    def get(self, key):
        return self.data.get(key)

    def put(self, key, info):
        if not self.path:
            return
        self.data[key] = info
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8")


@BACKENDS.register("ibm")
class IBMBackend:
    """เครื่องควอนตัมจริงของ IBM ผ่าน qiskit-ibm-runtime SamplerV2

    ตั้งค่าครั้งแรก (ดู docs/TODO_TO_RUN.md หัวข้อ A):
      1) python scripts/ibm_quantum.py save      # ใส่ API key + CRN (หรือเขียนใน .env)
      2) python scripts/ibm_quantum.py check     # ดูเครื่องที่ใช้ได้ + ความยาวคิว
      3) python scripts/ibm_quantum.py test      # ส่งวงจร Bell 2 คิวบิตทดสอบ (ใช้โควตาเล็กน้อย)
      4) python run.py -c configs/examples/ibm_real.yaml   (dry_run: true ก่อน แล้วค่อยเป็น false)
    """
    exact = False

    def __init__(self, bc, n_qubits, seed):
        self.bc, self.seed = bc, seed
        self.rt = require("qiskit_ibm_runtime", "เชื่อมต่อ IBM Quantum")
        from qiskit.transpiler import generate_preset_pass_manager
        self.service = connect_ibm(bc)
        try:
            self.backend = pick_ibm_backend(self.service, bc.get("backend_name"), n_qubits)
        except Exception as e:
            raise NotConfigured(f"หาเครื่อง IBM ไม่ได้ ({type(e).__name__}: {e}) — ตรวจ backend_name "
                                "ด้วย  python scripts/ibm_quantum.py check") from e
        if self.backend.num_qubits < n_qubits:
            raise NotConfigured(f"{self.backend.name} มี {self.backend.num_qubits} คิวบิต < โจทย์ {n_qubits} คิวบิต")
        print(f"    [ibm] เชื่อมต่อแล้ว: {self.backend.name} ({self.backend.num_qubits} คิวบิต)"
              f"{'  [dry_run: ไม่ส่งงาน]' if bc.get('dry_run', True) else ''}")
        self.pm = generate_preset_pass_manager(optimization_level=int(bc.get("optimization_level", 3)),
                                               backend=self.backend, seed_transpiler=seed)
        mode = bc.get("mode", "job")
        self._ctx = None
        if mode == "session":
            self._ctx = self.rt.Session(backend=self.backend)
        elif mode == "batch":
            self._ctx = self.rt.Batch(backend=self.backend)
        elif mode != "job":
            raise ValueError(f"quantum.backends.ibm.mode = '{mode}' ไม่รู้จัก (job | batch | session)")
        self.sampler = self.rt.SamplerV2(mode=self._ctx or self.backend)
        self._options = []
        if bc.get("dynamical_decoupling", True):
            self.sampler.options.dynamical_decoupling.enable = True
            self.sampler.options.dynamical_decoupling.sequence_type = bc.get("dd_sequence", "XpXm")
            self._options.append(f"dd={bc.get('dd_sequence', 'XpXm')}")
        if bc.get("twirling", False):
            self.sampler.options.twirling.enable_gates = True
            self.sampler.options.twirling.enable_measure = True
            self._options.append("twirl")
        self.cache = IBMJobCache(bc.get("job_cache", "results/ibm_jobs.json")) if bc.get("reuse_jobs", True) \
            else IBMJobCache(None)
        self.job_ids, self.jobs, self.last_counts = [], [], None

    def _isa_stats(self, isa):
        return dict(depth=isa.depth(), n_2q=sum(1 for ins in isa.data if ins.operation.num_qubits == 2))

    def distribution(self, ansatz, params, shots=4096):
        shots = int(shots)
        isa = self.pm.run(ansatz.circuit(params, measure=True))
        st = self._isa_stats(isa)
        max_2q = self.bc.get("max_2q", 1500)
        if max_2q is not None and st["n_2q"] > int(max_2q):
            raise NotConfigured(f"วงจรหลัง transpile มีเกต 2 คิวบิต {st['n_2q']} > max_2q={max_2q} "
                                f"(depth {st['depth']}) ผลจะเป็น noise เกือบทั้งหมด — ลด p/คิวบิต หรือเพิ่ม max_2q")
        if self.bc.get("dry_run", True):
            raise NotConfigured(f"dry_run: ไม่ส่งงาน (วงจรบน {self.backend.name}: depth {st['depth']}, "
                                f"2q {st['n_2q']}) — ตั้ง quantum.backends.ibm.dry_run=false เมื่อพร้อม")
        key = IBMJobCache.key(isa, shots, self.backend.name, ",".join(self._options))
        hit = self.cache.get(key)
        job, cached = None, False
        if hit:
            try:
                job = self.service.job(hit["job_id"])
                if job.status() in ("ERROR", "CANCELLED"):
                    print(f"    [ibm] job เดิม {hit['job_id']} สถานะ {job.status()} -> ส่งใหม่")
                    job = None
                else:
                    cached = True
                    print(f"    [ibm] ใช้ job เดิม {hit['job_id']} (job cache) สถานะ {job.status()}")
            except Exception as e:
                print(f"    [ibm] ดึง job เดิมไม่ได้ ({e}) -> ส่งใหม่")
                job = None
        if job is None:
            job = self.sampler.run([isa], shots=shots)
            self.cache.put(key, dict(job_id=job.job_id(), backend=self.backend.name, shots=shots,
                                     submitted=time.strftime("%Y-%m-%d %H:%M:%S"), **st))
            print(f"    [ibm] ส่งงาน {job.job_id()} ไป {self.backend.name} ({shots} shots, 2q={st['n_2q']}) รอผล ...")
        self.job_ids.append(job.job_id())
        info = dict(job_id=job.job_id(), backend=self.backend.name, shots=shots, cached=cached, **st)
        self.jobs.append(info)
        timeout = self.bc.get("result_timeout_s")
        try:
            result = job.result(timeout=float(timeout)) if timeout else job.result()
        except self.rt.exceptions.RuntimeJobTimeoutError as e:
            info["status"] = "PENDING"
            raise NotConfigured(f"job {job.job_id()} ยังไม่เสร็จใน {timeout} s — รันคำสั่งเดิมอีกครั้งภายหลัง "
                                "จะดึงผล job เดิมให้ (ไม่ส่งซ้ำ)") from e
        except Exception as e:
            info["status"] = "FAILED"
            raise NotConfigured(f"job {job.job_id()} ล้มเหลว: {type(e).__name__}: {e}") from e
        info["status"] = "DONE"
        try:
            info["usage_s"] = (job.metrics().get("usage") or {}).get("quantum_seconds")
        except Exception:
            pass
        self.last_counts = pub_counts(result[0])
        return counts_to_dist(self.last_counts)

    def close(self):
        if self._ctx is not None:
            self._ctx.close()
            self._ctx = None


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
