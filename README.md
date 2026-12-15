# cellsite_qopt — การหาค่ากำลังส่งที่เหมาะสมของ cell site ด้วยวิธีดั้งเดิมและควอนตัม

โครงโค้ดงานวิจัยที่ทำงานต่อเนื่องตั้งแต่ **ข้อมูลเสา → ช่องสัญญาณ (ns-3 / สูตร 3GPP) → โจทย์ optimization → baseline แบบดั้งเดิม → QUBO → วงจรควอนตัม (เครื่องจำลอง / IBM) → ตรวจคำตอบด้วยการจำลอง LTE ใน ns-3**
ทุกจุดเลือกวิธีได้จากไฟล์ YAML ไฟล์เดียว จึงเทียบ encoding / ansatz / mixer / จำนวนชั้น / penalty ได้โดยไม่ต้องแก้โค้ด

> ต่อยอดจากต้นแบบ `../quantum_power_control_v2` (สูตร QUBO แบบ one-hot + unbalanced penalty และค่าตั้งต้นเดียวกัน)

## โจทย์

เลือกระดับกำลังส่ง `p_i ∈ {L ระดับ}` ของแต่ละ sector `i` เพื่อ **ลดพลังงานรวม** `Σ (P0 + Δp·p_i)` (แบบจำลอง EARTH)
โดยทุกจุดทดสอบ `u` ต้องมี `SINR_u = g[u,s]p_s / (Σ_{j≠s} g[u,j]p_j + N0) ≥ Γ`
(เงื่อนไขนี้เป็นอสมการเชิงเส้นใน `p` จึงแปลงเป็น QUBO และ MILP ได้ตรง ๆ)

## ลำดับขั้น (ไฟล์ `qcellopt/experiments/pipeline.py`)

| ขั้น | ทำอะไร | โมดูล | เลือกได้ |
|---|---|---|---|
| 1 network | สร้าง/นำเข้าเสา, sector, จุดทดสอบ | `network/` | `random` (hex/line/uniform) หรือ `file` (csv/xlsx/parquet/json, x-y หรือ lat-lon) |
| 2 channel | channel gain `g[u,j]` | `channel/`, `ns3/` | `ns3_run` (ns-3 คำนวณ, ค่าตั้งต้น), `3gpp_analytic` (สูตรใน Python, ใช้สำรองเมื่อไม่มี ns-3), `ns3_file` |
| 3 problem | SINR + objective | `problem/` | `energy`, `tx_power`, ระดับกำลังส่ง (รวม `off`) |
| 4 baseline | คำตอบอ้างอิง + วิธีเทียบ | `classical/` | `brute_force`, `milp`, `max_power`, `greedy` |
| 5 QUBO | encode + penalty, **ตรวจว่า ground state = คำตอบจริง** | `encoding/`, `qubo.py` | `one_hot`, `unary`, `binary` × `unbalanced`, `slack`, `none` |
| 6 baseline บน QUBO | เทียบอย่างยุติธรรมบน QUBO เดียวกัน | `classical/` | `sa_qubo` (simulated annealing) |
| 7 quantum | หา γ, β (train) → วัดผล (sample) → นับเกต | `quantum/` | ansatz `qaoa` (mixer `x`/`xy_ring`/`xy_full`), `hea`; backend `numpy`/`statevector`/`aer`/`ibm` |
| 8 validate | จำลอง LTE ใน ns-3 ด้วยกำลังส่งของทุกวิธี → SINR จริงผ่านเป้าหรือไม่; เทียบ gain กับ ns-3 | `ns3/validate.py` | `ns3_lte.channel`: `ns3_model` / `gain_matrix` |
| 9 บันทึก | ผล + เวลาแต่ละขั้น | `results/<ชื่อ>_<เวลา>/` | **`report.xlsx` / `report.md`** (สรุปสถานี, ผู้ใช้, gain จาก ns-3/3GPP, ค่าที่ใช้, ผลทุกวิธี, SINR รายผู้ใช้), `results.json`, `summary.csv`, `ns3_validation.csv`, `network.png`, `circuit_*.qasm` |

## ติดตั้งและรัน

```powershell
cd "D:\cell site\cellsite_qopt"
pip install -r requirements.txt
python -m pytest -q                       # ทดสอบ 30 ข้อ (ns-3 2 ข้อ, Qiskit 3 ข้อ — ข้ามถ้าไม่มี)
python run.py                             # ค่าตั้งต้น: 2 site × 2 sector × 3 ระดับ = 12 คิวบิต (one-hot), gain + ตรวจผลด้วย ns-3
```

ตัวอย่างอื่น

```powershell
python run.py --set encoding.name=unary --set quantum.ansatz.reps=[1,2,3]
python run.py --set quantum.ansatz.qaoa.mixer=xy_ring
python run.py --set quantum.backends.aer.noise=fake:FakeBrisbane --set quantum.resources.target=fake:FakeBrisbane
python run.py --set quantum.ansatz.name=hea --set quantum.train.backend=statevector
python run.py -c configs/examples/from_file_xy.yaml      # นำเข้าเสาจาก data/sites_example.csv
python run.py -c configs/examples/vienna_lte.yaml        # เสาจริงจากชุดข้อมูล Vienna (lat/lon)
python run.py -c configs/examples/vienna_measured.yaml   # เสาจริง + ตำแหน่งผู้ใช้ที่วัดจริง (Vienna phone) -> test_points.csv เทียบค่าวัดกับแบบจำลอง
python scripts/prepare_shanghai.py; python run.py -c configs/examples/shanghai_telecom.yaml   # เสาจริงจาก Shanghai Telecom
python run.py -c configs/examples/ns3_full.yaml          # ns-3 สุ่ม LOS + shadowing
python run.py -c configs/examples/prototype_tr36942.yaml # ค่าชุดเดิม (สูตร TR 36.942) + ตรวจด้วย ns-3
python run.py --set channel.model=3gpp_analytic          # ไม่ใช้ ns-3 คำนวณ gain (ยังตรวจผลด้วย ns-3)
python sweep.py -c configs/sweep_encodings.yaml          # เทียบ encoding × mixer × p
python sweep.py -c configs/sweep_penalty.yaml            # จูน penalty
```

รันแยกขั้น (ns-3 + classical บน HPC → sample บนเครื่อง IBM จริง → รวมผล) ดู [`split/README.md`](split/README.md)

ถ้ายังไม่ได้ติดตั้ง Qiskit โปรแกรมยังรันได้ (ใช้ numpy จำลอง QAOA) และจะบันทึกว่าข้ามขั้นไหนไว้ใน `results.json → skipped`

## โครงสร้างไฟล์

```
cellsite_qopt/
├─ run.py / sweep.py            รันหนึ่งครั้ง / รันแบบตาราง
├─ configs/default.yaml         ค่าตั้งต้นทั้งหมด (มีคอมเมนต์ทุกค่า)
├─ configs/sweep_*.yaml         ตัวอย่างการเทียบ
├─ configs/examples/            ตัวอย่างนำเข้าเสาจากไฟล์
├─ data/sites_example.csv       รูปแบบไฟล์เสา
├─ ns3/cellsite-ns3/            โปรแกรม ns-3 (โหมด gain + โหมด lte) — Python build ให้อัตโนมัติ
├─ qcellopt/
│  ├─ network/   sites.py (สุ่ม/นำเข้า), test_points.py
│  ├─ channel/   analytic.py (3GPP), ns3.py (gain จาก ns-3)
│  ├─ ns3/       __init__.py (หา/build/รัน ns-3 ผ่าน WSL), validate.py (ตรวจด้วย LTE)
│  ├─ problem/   SINR, พลังงาน, เงื่อนไขเชิงเส้น
│  ├─ classical/ brute force, MILP, max power, greedy, SA
│  ├─ encoding/  encodings.py (one_hot/unary/binary), penalties.py, build_qubo
│  ├─ qubo.py    QUBO + แปลงเป็น Ising
│  ├─ quantum/   ansatz.py, backends.py (numpy/statevector/aer/ibm), train.py
│  ├─ metrics.py P(optimal), P(feasible), gap, approximation ratio
│  └─ experiments/pipeline.py
├─ tests/test_core.py
└─ docs/
   ├─ CONFIG_GUIDE.md           อธิบายทุกจุดที่ปรับได้ + แนวทางทดลอง
   ├─ TODO_TO_RUN.md            การตั้งค่า ns-3 และสิ่งที่ต้องเติมก่อนใช้เครื่อง IBM จริง
   ├─ EXTENDING.md              วิธีเพิ่ม encoding / ansatz / baseline / channel model ใหม่
   ├─ cellsite_qopt_code_guide.pdf   อธิบายการทำงานของโค้ดทุกไฟล์อย่างละเอียด (สร้างจาก code_guide/)
   └─ cellsite_qopt_overview.pdf     ภาพรวมเดิม (ก่อนเพิ่ม ns-3)
```

## สถานะ

| ส่วน | สถานะ |
|---|---|
| เสาแบบสุ่ม / นำเข้าไฟล์ (รวม Vienna) | ✅ รันและทดสอบแล้ว |
| channel 3GPP analytic | ✅ |
| brute force, MILP, max power, greedy, SA บน QUBO | ✅ (MILP = brute force ตรวจในเทสต์) |
| QUBO 3 encoding × 3 วิธี penalty, ตรวจ ground state | ✅ |
| QAOA (numpy) X / XY mixer, HEA (Qiskit) | ✅ numpy ตรงกับ Qiskit Statevector (ตรวจในเทสต์) |
| Aer (ไม่มี noise / noise จาก FakeBrisbane), นับเกต, ส่งออก QASM 3 | ✅ ทดสอบกับ qiskit 2.6.2 |
| **IBM เครื่องจริง** | ✅ พร้อมใช้ (ทดสอบด้วย fake backend) — `python scripts/ibm_quantum.py save` → `check` → `test` แล้ว `python run.py -c configs/examples/ibm_real.yaml` ดู `docs/TODO_TO_RUN.md` หัวข้อ A |
| **ns-3** gain (`ns3_run`) + ตรวจด้วย LTE (`validation.ns3_lte`) | ✅ ใช้ ns-3-dev ใน WSL; gain ตรงกับสูตร UMa (< 0.001 dB), SINR ของ LTE ตรงกับสูตร SINR (ตรวจในเทสต์) |
