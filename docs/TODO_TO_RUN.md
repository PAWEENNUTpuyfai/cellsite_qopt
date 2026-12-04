# สิ่งที่ต้องเติมก่อนใช้งานส่วนที่ยังรันไม่ได้

| ส่วน | ใช้ได้เลย | ต้องเติม |
|---|---|---|
| numpy / statevector / Aer (รวม noise จาก fake backend) | ✅ | แค่ `pip install -r requirements.txt` |
| **IBM Quantum เครื่องจริง** | ❌ | บัญชี + token + instance + ปิด dry_run (หัวข้อ A) |
| **ns-3** | ✅ บนเครื่องนี้ (WSL `~/ns-3-dev`) | เครื่องอื่น: ติดตั้ง ns-3 + WSL (หัวข้อ B) — โปรแกรม build ให้อัตโนมัติ |
| ข้อมูลเสาของคุณเอง | ✅ (มีตัวอย่าง) | ตั้ง `network.file.*` ให้ตรงกับไฟล์ (หัวข้อ C) |

---

## A. IBM Quantum (เครื่องจริง)

โค้ดอยู่ที่ `qcellopt/quantum/backends.py → IBMBackend` ใช้ `qiskit-ibm-runtime` (SamplerV2)
**สถานะ: เขียนแล้วแต่ยังไม่ได้ส่งงานจริง** ทดสอบได้ถึงขั้นสร้างวงจร, transpile ไปยัง fake backend และส่งออก QASM

### ขั้นตอน
1. ติดตั้ง: `pip install qiskit-ibm-runtime` (อยู่ใน requirements แล้ว)
2. สมัคร/เข้าสู่ระบบ IBM Quantum Platform → สร้าง **API key** และดู **CRN ของ instance** (Open plan ฟรีแต่มีเวลาจำกัดต่อเดือน)
3. ตั้ง token (เลือกวิธีใดวิธีหนึ่ง)
   - ตัวแปรแวดล้อม (PowerShell): `$env:QISKIT_IBM_TOKEN = "<API key>"`
   - หรือบันทึกในเครื่องครั้งเดียว:
     ```python
     from qiskit_ibm_runtime import QiskitRuntimeService
     QiskitRuntimeService.save_account(channel="ibm_quantum_platform", token="<API key>",
                                       instance="<CRN>", set_as_default=True)
     ```
4. เติมใน config (`configs/default.yaml` หรือไฟล์ของคุณ):
   ```yaml
   quantum:
     sample:
       backend: ibm
       fallback: null
     backends:
       ibm:
         instance: "crn:v1:bluemix:public:quantum-computing:..."   # TODO
         backend_name: null        # TODO: ชื่อเครื่อง หรือ null = คิวว่างสุด
         mode: job                 # Open plan ใช้ session ไม่ได้ -> job หรือ batch
         dry_run: true             # ขั้นแรก: เชื่อมต่อ + transpile + นับเกตบนเครื่องจริง โดยยังไม่ส่งงาน
     resources:
       target: ibm                 # นับเกตตาม topology ของเครื่องที่เชื่อมต่อ
   ```
5. รันแบบ dry run: `python run.py --set quantum.sample.backend=ibm --set quantum.sample.fallback=null --set quantum.resources.target=ibm`
   → ตรวจ `results.json → quantum.p*.resources.transpiled` (depth, n_2q) ว่าไม่ลึกเกินไป (แนะนำ n_2q ไม่เกินหลักร้อยสำหรับ Heron/Eagle)
6. ส่งงานจริง: `--set quantum.backends.ibm.dry_run=false` และ **ใช้ p เดียว** เช่น `--set quantum.ansatz.reps=[1]`
   - job id จะถูกบันทึกใน `results.json → ibm_job_ids`
   - แนะนำ: train ด้วย `numpy` (ค่าตั้งต้น) แล้ว sample บน `ibm` → 1 job ต่อค่า p
   - ห้ามตั้ง `quantum.train.backend: ibm` ถ้าไม่ตั้งใจ: จะส่งงาน `maxiter × restarts` ครั้ง

### ยังไม่ได้ทดสอบ / อาจต้องปรับ
- `mode: session` / `batch` (ปิด context ด้วย `IBMBackend.close()` — pipeline ยังไม่ได้เรียก ให้เพิ่มถ้าใช้ session)
- ตัวเลือก error mitigation ของ SamplerV2 (`dynamical_decoupling`, `twirling`) ชื่อ option อาจเปลี่ยนตามรุ่นของ qiskit-ibm-runtime
- วงจร XY mixer ใช้ `StatePreparation` (W state) ซึ่ง transpile เป็นเกตจำนวนมาก — ถ้าลึกเกินไปให้เขียนวงจร W state แบบเฉพาะ (จุดปรับใน `QAOAAnsatz.circuit`)
- ยังไม่มีการลดผลของ readout error (เช่น M3 / TREX ผ่าน EstimatorV2) — เพิ่มได้ใน `IBMBackend.distribution`

---

## B. ns-3

**สถานะ: ใช้งานได้แล้ว** — ทดสอบกับ ns-3-dev (ต.ค. 2026) ใน WSL2 Ubuntu 24.04 บนเครื่องนี้
- ฝั่ง Python: `qcellopt/ns3/__init__.py` (หา ns-3, build, รัน), `qcellopt/channel/ns3.py` (gain), `qcellopt/ns3/validate.py` (ตรวจด้วย LTE)
- ฝั่ง ns-3: `ns3/cellsite-ns3/cellsite-ns3.cc` โปรแกรมเดียว 2 โหมด
  - `--mode=gain` : gain ทุกคู่ด้วย `ThreeGpp{Uma,UmiStreetCanyon,Rma}PropagationLossModel` + channel condition + shadowing
  - `--mode=lte`  : จำลอง LTE downlink (โมดูล `lte`) ด้วยกำลังส่งจาก optimizer แล้ววัด SINR ที่ UE รายงาน
  - สายอากาศ `CellsiteSectorAntenna` = สูตร 3GPP เดียวกับ `analytic.py` (รองรับ tilt เมื่อ `use_vertical: true`)

### ใช้งานบนเครื่องนี้
ไม่ต้องตั้งค่าเพิ่ม: `python run.py` จะหา `~/ns-3-dev` ใน WSL, คัดลอก `.cc` ไป `scratch/cellsite-ns3/` และ build ให้ครั้งแรก (ราว 1 นาที)
ครั้งต่อไปจะ build ใหม่เฉพาะเมื่อไฟล์ `.cc` เปลี่ยน

### ติดตั้งบนเครื่องอื่น
1. ติดตั้ง ns-3 (Linux หรือ **WSL2** บน Windows):
   ```bash
   git clone https://gitlab.com/nsnam/ns-3-dev.git ~/ns-3-dev && cd ~/ns-3-dev
   ./ns3 configure --build-profile=optimized --enable-modules=lte,propagation,antenna,mobility
   ./ns3 build
   ```
2. ถ้า ns-3 ไม่ได้อยู่ที่ `~/ns-3-dev` หรือ `~/ns-3.*` ให้ตั้ง `channel.ns3.ns3_root`
3. ถ้า WSL มีหลาย distro ให้ตั้ง `channel.ns3.wsl_distro`
4. ทดสอบ: `python -m pytest -q -m ns3` (2 ข้อ: gain ของ ns-3 = สูตร UMa ใน Python และ SINR ของ LTE = สูตร SINR)

### รันโปรแกรม ns-3 เอง (ไม่ผ่าน Python)
ไฟล์อินพุตของทุกการรันอยู่ใน `results/<run>/ns3/` (`gain/`, `lte/cfg*/`)
```bash
cd ~/ns-3-dev
./ns3 run --cwd="/mnt/d/cell site/cellsite_qopt/results/<run>/ns3/gain" "cellsite-ns3 --mode=gain --scenario=UMa --condition=nlos"
./ns3 run --cwd="/mnt/d/cell site/cellsite_qopt/results/<run>/ns3/lte/cfg0" "cellsite-ns3 --mode=lte --nRb=50"
./ns3 run "cellsite-ns3 --PrintHelp"      # ดูตัวเลือกทั้งหมด
```

### ข้อควรรู้
- ns-3-dev รุ่นใหม่: mobility ต้องผูกกับ `Node` (ไม่เช่นนั้น `GetO2iVehicularLoss` segfault) — โปรแกรมจัดการให้แล้ว
- UMa ของ ns-3 เตือนเมื่อความสูงเสา ≠ 25 m หรือระยะ < 10 m / > 5 km (คำนวณต่อแต่ไม่อยู่ในช่วงที่ 3GPP รับรอง)
- โหมด lte ปิด radio link failure และวัด SINR จากช่องควบคุม (interference เต็มโหลด) เพื่อให้ตรงกับสมมติฐานของโจทย์
- ต้องการจำลองละเอียดกว่านี้ (5G-LENA, traffic, scheduler, fading): เขียน scenario ใหม่ที่ส่งออก `gain.csv`
  รูปแบบ `ue_id, sector_id, gain_db` แล้วใช้ `channel.model: ns3_file`
- ไฟล์ `test-ns-3.xlsx` ในโฟลเดอร์หลักมีเพียง RSRP/SINR ของ serving cell ไม่ใช่ gain ทุกคู่ จึงใช้กับ `ns3_file` ตรง ๆ ไม่ได้

---

## C. ข้อมูลเสาของคุณเอง

1. คัดลอก `configs/examples/from_file_xy.yaml` (พิกัดเมตร) หรือ `vienna_lte.yaml` (lat/lon)
2. แก้ `network.file.path`, `coords`, `columns` ให้ตรงกับหัวคอลัมน์ในไฟล์
3. ใช้ `filters` และ `select` (`max_sites`, `max_sectors`, `dedupe_azimuth_deg`) ให้เหลือ sector ไม่มาก — จำนวนคิวบิต ≈ sector × (L, L−1 หรือ ⌈log2 L⌉)
4. ไฟล์ .xlsx ต้องมี `openpyxl` (อยู่ใน requirements แล้ว)
5. ปรับ `problem.sinr_target_db` ให้โจทย์ไม่ง่ายเกินไป (ดู `n_feasible` ของ brute_force ใน results.json: ถ้าเท่ากับทุกแบบ แปลว่าเงื่อนไขไม่มีผล)
   - ตัวอย่าง Vienna เป็นเขตเมืองหนาแน่น ซึ่ง interference มีผลมากกว่า noise ทำให้คำตอบมักเป็น "ทุก sector ส่งต่ำสุด" เว้นแต่ตั้ง Γ สูง (17 dB)

---

## D. ข้อจำกัดที่รู้แล้ว
- numpy / ตรวจ QUBO แบบไล่ทุก bitstring ใช้ได้ถึงประมาณ 22–24 คิวบิต (หน่วยความจำ 2^N)
- `binary` encoding ที่ใช้มากกว่า 2 บิตต่อ sector (L > 4): penalty ความถูกต้องเป็นแบบประมาณ (`validity_penalty: approx_unbalanced`)
- `slack` จำนวนบิตน้อยอาจทำให้ ground state ไม่ตรงคำตอบจริง (ดู `ground_state_matches_optimum`)
- ค่าตั้งต้นของ penalty มาจากต้นแบบ 4 sector ต้องจูนใหม่เมื่อเปลี่ยนเครือข่าย
