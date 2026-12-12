# สิ่งที่ต้องเติมก่อนใช้งานส่วนที่ยังรันไม่ได้

| ส่วน | ใช้ได้เลย | ต้องเติม |
|---|---|---|
| numpy / statevector / Aer (รวม noise จาก fake backend) | ✅ | แค่ `pip install -r requirements.txt` |
| **IBM Quantum เครื่องจริง** | ✅ (ทดสอบด้วย fake backend) | บัญชี: `python scripts/ibm_quantum.py save` แล้วปิด dry_run (หัวข้อ A) |
| **ns-3** | ✅ บนเครื่องนี้ (WSL `~/ns-3-dev`) | เครื่องอื่น: ติดตั้ง ns-3 + WSL (หัวข้อ B) — โปรแกรม build ให้อัตโนมัติ |
| ข้อมูลเสาของคุณเอง | ✅ (มีตัวอย่าง) | ตั้ง `network.file.*` ให้ตรงกับไฟล์ (หัวข้อ C) |

---

## A. IBM Quantum (เครื่องจริง)

โค้ด: `qcellopt/quantum/backends.py → IBMBackend` (qiskit-ibm-runtime SamplerV2) และสคริปต์ `scripts/ibm_quantum.py`
**สถานะ:** เส้นทางส่งงานทั้งหมด (transpile → SamplerV2 → counts → job cache) ทดสอบด้วย fake backend แบบ local แล้ว
(`pytest -k ibm`) — เหลือแค่ใส่บัญชีของคุณ

### ขั้นตอน
1. สมัคร/เข้าสู่ระบบ https://quantum.cloud.ibm.com → สร้าง **API key** และคัดลอก **CRN ของ instance**
   (Open plan ฟรี 10 นาทีต่อเดือน)
2. บันทึกบัญชี (เลือกวิธีเดียว)
   - `python scripts/ibm_quantum.py save` → ใส่ API key (ไม่แสดงบนจอ) + CRN → เก็บใน `~/.qiskit/qiskit-ibm.json`
   - หรือคัดลอก `.env.example` เป็น `.env` แล้วเติม `QISKIT_IBM_TOKEN` / `QISKIT_IBM_INSTANCE` (`.env` อยู่ใน .gitignore แล้ว)
3. ตรวจการเชื่อมต่อ: `python scripts/ibm_quantum.py check` → รายชื่อเครื่อง, จำนวนคิวบิต, ความยาวคิว
4. ทดสอบเครื่องจริง: `python scripts/ibm_quantum.py test` → วงจร Bell 200 shots (ใช้ไม่กี่วินาที) สัดส่วน 00+11 ควร > 0.9
5. Dry run (ไม่เสียโควตา): `python run.py -c configs/examples/ibm_real.yaml`
   → log แสดงเครื่องที่เชื่อมต่อ และ depth / เกต 2 คิวบิตของวงจรหลัง transpile (`results.json → quantum.p1.resources`)
6. ส่งงานจริง: `python run.py -c configs/examples/ibm_real.yaml --set quantum.backends.ibm.dry_run=false`
   - train บน `numpy` (ฟรี) แล้ว sample บน IBM → **1 job ต่อค่า p**
   - ผล: `ibm_counts_p1.json` (counts ดิบ), `results.json → ibm` (เครื่อง, job id, depth, n_2q, เวลาที่ใช้)
   - ดู job: `python scripts/ibm_quantum.py job <job_id>` หรือ `python scripts/ibm_quantum.py jobs`

### กลไกป้องกันโควตา
| ค่า (`quantum.backends.ibm.*`) | ค่าตั้งต้น | ผล |
|---|---|---|
| `dry_run` | `true` | เชื่อมต่อ + transpile + นับเกต แต่ไม่ส่งงาน |
| `max_2q` | `1500` | ไม่ส่งงานถ้าวงจรมีเกต 2 คิวบิตเกินนี้ (ผลจะเป็น noise) |
| `reuse_jobs` / `job_cache` | `true` / `results/ibm_jobs.json` | วงจร+shots+เครื่องเดิม → ดึงผล job เดิม ไม่ส่งซ้ำ |
| `result_timeout_s` | `null` (รอจนเสร็จ) | หมดเวลาแล้ว job ยังอยู่ในคิว — รันคำสั่งเดิมอีกครั้งภายหลังจะดึงผลให้ |
| `allow_train` | `false` | กัน `quantum.train.backend: ibm` (จะส่งงาน maxiter × restarts ครั้ง) |

### ข้อควรรู้
- `mode: session` ใช้ไม่ได้กับ Open plan → ใช้ `job` หรือ `batch` (pipeline ปิด session/batch ให้เสมอแม้เกิด error)
- error mitigation: `dynamical_decoupling` (+ `dd_sequence`), `twirling` — ชื่อ option อาจเปลี่ยนตามรุ่นของ qiskit-ibm-runtime
- วงจร XY mixer ใช้ `StatePreparation` (W state) ซึ่ง transpile เป็นเกตจำนวนมาก — ถ้าเกิน `max_2q` ให้ใช้ mixer `x`
- ยังไม่มีการลดผลของ readout error แบบ M3 — เพิ่มได้ใน `IBMBackend.distribution` (counts ดิบเก็บไว้ใน `ibm_counts_p*.json` แล้ว)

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
