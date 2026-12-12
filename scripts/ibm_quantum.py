"""เชื่อมต่อ IBM Quantum (เครื่องจริง) — ตั้งค่า / ตรวจ / ทดสอบ / ดู job

    python scripts/ibm_quantum.py save                 # บันทึก API key + CRN ในเครื่อง (ถามแบบซ่อนตัวอักษร)
    python scripts/ibm_quantum.py check                # ทดสอบเชื่อมต่อ + รายชื่อเครื่อง + ความยาวคิว
    python scripts/ibm_quantum.py test [--backend X]   # ส่งวงจร Bell 2 คิวบิต 200 shots (ใช้โควตาไม่กี่วินาที)
    python scripts/ibm_quantum.py job <job_id>         # ดูสถานะ/ผลของ job
    python scripts/ibm_quantum.py jobs [-n 10]         # job ล่าสุดของบัญชี

ลำดับการหา token: ตัวแปรแวดล้อม/.env (QISKIT_IBM_TOKEN, QISKIT_IBM_INSTANCE) -> บัญชีที่ save ไว้
"""
import argparse
import getpass
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qcellopt.quantum.backends import connect_ibm, pick_ibm_backend, pub_counts  # noqa: E402
from qcellopt.utils import NotConfigured, load_dotenv, require  # noqa: E402

CHANNEL = "ibm_quantum_platform"


def cmd_save(a):
    rt = require("qiskit_ibm_runtime", "เชื่อมต่อ IBM Quantum")
    print("API key: quantum.cloud.ibm.com -> ไอคอนผู้ใช้/Dashboard -> API key -> Create")
    print("CRN    : quantum.cloud.ibm.com -> Instances -> คัดลอก CRN (ขึ้นต้นด้วย crn:v1:...)  เว้นว่างได้\n")
    token = a.token or getpass.getpass("API key (ไม่แสดงบนจอ): ").strip()
    instance = a.instance if a.instance is not None else input("CRN ของ instance (Enter = ข้าม): ").strip()
    if not token:
        sys.exit("ไม่ได้ใส่ API key")
    rt.QiskitRuntimeService.save_account(channel=CHANNEL, token=token, instance=instance or None,
                                         set_as_default=True, overwrite=True)
    print("บันทึกแล้วใน ~/.qiskit/qiskit-ibm.json  -> ทดสอบด้วย:  python scripts/ibm_quantum.py check")


def _service():
    try:
        return connect_ibm({"channel": CHANNEL})
    except NotConfigured as e:
        sys.exit(str(e))


def cmd_check(a):
    svc = _service()
    print("เชื่อมต่อสำเร็จ")
    try:
        for inst in svc.instances():
            print(f"  instance: {inst.get('name')}  plan={inst.get('plan')}  crn={str(inst.get('crn'))[:40]}...")
    except Exception:
        pass
    rows = []
    for be in svc.backends(simulator=False):
        try:
            st = be.status()
            rows.append((be.name, be.num_qubits, st.operational, st.pending_jobs, getattr(be, "processor_type", {})))
        except Exception as e:
            rows.append((be.name, be.num_qubits, None, None, repr(e)))
    print(f"\n{'เครื่อง':<18}{'คิวบิต':>7}{'พร้อม':>8}{'คิว':>7}  processor")
    for name, nq, op, q, proc in sorted(rows, key=lambda r: (r[3] is None, r[3] or 0)):
        fam = proc.get("family", "") if isinstance(proc, dict) else proc
        print(f"{name:<18}{nq:>7}{str(op):>8}{str(q):>7}  {fam}")
    try:
        lb = svc.least_busy(operational=True, simulator=False)
        print(f"\nคิวว่างสุดตอนนี้: {lb.name}  (ใช้ backend_name: null ใน config = เลือกตัวนี้อัตโนมัติ)")
    except Exception:
        pass


def cmd_test(a):
    qiskit = require("qiskit", "สร้างวงจร")
    from qiskit.transpiler import generate_preset_pass_manager
    rt = require("qiskit_ibm_runtime", "เชื่อมต่อ IBM Quantum")
    svc = _service()
    be = pick_ibm_backend(svc, a.backend, 2)
    qc = qiskit.QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure_all()
    isa = generate_preset_pass_manager(optimization_level=1, backend=be).run(qc)
    job = rt.SamplerV2(mode=be).run([isa], shots=a.shots)
    print(f"ส่งงาน {job.job_id()} ไป {be.name} ({a.shots} shots) — รอผล (อาจรอคิวหลายนาที, Ctrl+C แล้วดูภายหลังด้วย "
          f"'job {job.job_id()}')")
    counts = pub_counts(job.result()[0])
    print("counts:", dict(sorted(counts.items(), key=lambda kv: -kv[1])))
    good = (counts.get("00", 0) + counts.get("11", 0)) / max(sum(counts.values()), 1)
    print(f"สัดส่วน 00+11 = {good:.3f}  (อุดมคติ 1.0; เครื่องจริงปกติ > 0.9) -> เครื่องจริงใช้งานได้")


def cmd_job(a):
    svc = _service()
    job = svc.job(a.job_id)
    print(f"job {a.job_id}: backend={job.backend().name} status={job.status()}")
    if job.status() == "DONE":
        c = pub_counts(job.result()[0])
        top = sorted(c.items(), key=lambda kv: -kv[1])[: a.top]
        print(f"shots={sum(c.values())}  ผลที่พบบ่อยสุด {len(top)} ค่า (bitstring q_N-1...q_0):")
        for k, v in top:
            print(f"  {k}  {v}")
        try:
            print("usage:", job.metrics().get("usage"))
        except Exception:
            pass


def cmd_jobs(a):
    svc = _service()
    for job in svc.jobs(limit=a.n):
        try:
            print(f"{job.job_id()}  {job.creation_date:%Y-%m-%d %H:%M}  {job.backend().name:<16} {job.status()}")
        except Exception as e:
            print(job.job_id(), repr(e))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    load_dotenv()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("save")
    s.add_argument("--token", default=None, help="ไม่แนะนำ (จะค้างใน history ของ shell) — ปล่อยว่างเพื่อพิมพ์แบบซ่อน")
    s.add_argument("--instance", default=None)
    sub.add_parser("check")
    s = sub.add_parser("test")
    s.add_argument("--backend", default=None, help="ชื่อเครื่อง (ไม่ใส่ = คิวว่างสุด)")
    s.add_argument("--shots", type=int, default=200)
    s = sub.add_parser("job")
    s.add_argument("job_id")
    s.add_argument("--top", type=int, default=10)
    s = sub.add_parser("jobs")
    s.add_argument("-n", type=int, default=10)
    a = ap.parse_args()
    {"save": cmd_save, "check": cmd_check, "test": cmd_test, "job": cmd_job, "jobs": cmd_jobs}[a.cmd](a)
