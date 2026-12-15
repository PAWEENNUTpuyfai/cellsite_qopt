# split/ — รันแยกขั้น: ns-3 (เครื่องนี้) · คำนวณหนัก (HPC) · IBM Quantum (เครื่องจริง)

โฟลเดอร์นี้ **ไม่แก้โค้ดเดิม** (`run.py`, `sweep.py`, `qcellopt/` ใช้ได้เหมือนเดิมทุกอย่าง) แค่เรียกฟังก์ชันชุดเดียวกัน
แล้วแบ่งงานเป็นขั้นที่สั่งรันแยกเครื่องได้ ส่งต่อกันด้วยไฟล์ pickle ในโฟลเดอร์งาน

## ทำไมแยกแบบนี้

| ส่วน | โตตามขนาดโจทย์ | รันที่ |
|---|---|---|
| ns-3 gain + noise | น้อย (รันครั้งเดียว) | เครื่องที่มี ns-3 (Windows + WSL) — **ขั้น 0** |
| brute force (L^n), MILP, SA, train QAOA (หน่วยความจำ 2^คิวบิต) | **มาก** | **HPC — ขั้น 1** (ไม่ต้องมี ns-3) |
| sample บนเครื่องควอนตัม | — | เครื่องที่มีบัญชี IBM — **ขั้น 2** |
| ตรวจคำตอบด้วย ns-3 LTE | น้อย (1 ครั้งต่อคำตอบที่ไม่ซ้ำ) | เครื่องที่มี ns-3 — **ขั้น 3 `--validate`** |

```
 เครื่องนี้ (ns-3)        HPC                             IBM                     เครื่องนี้ (ns-3)
┌───────────────┐ ns3_bundle ┌──────────────────────┐ bundle ┌─────────────────┐ stage2 ┌────────────────────┐
│ stage0_ns3.py │ ─────────► │ stage1_hpc.py        │ ─────► │ stage2_ibm.py   │ ─────► │ stage3_merge.py    │
│ เสา, จุดทดสอบ   │   .pkl     │ --from-stage0        │  .pkl  │ ใช้ γ,β จากขั้น 1 │        │ --validate         │
│ gain + noise  │            │ classical, QUBO, SA  │        │ sample บน IBM   │        │ ns-3 LTE ทุกคำตอบ   │
│ จาก ns-3      │            │ train γ,β (จำลอง)    │        │ --submit        │        │ รายงานรวม          │
└───────────────┘            └──────────────────────┘        └─────────────────┘        └────────────────────┘
```

โฟลเดอร์งาน (job dir) หนึ่งชุด — คัดลอกทั้งโฟลเดอร์ไปมาระหว่างเครื่องได้

```
results/split/<name>_<เวลา>/
├─ stage0_ns3/   ns3_bundle.pkl, stage0.json, sectors.csv, gain_db.csv, ns3/gain/
├─ stage1_hpc/   bundle.pkl, results.json, summary.csv, report.xlsx/md, circuit_*.qasm
├─ stage2_ibm/   results.json (job id, ผลวัด), ibm_counts_p*.json, circuit_*.qasm
└─ final/        results.json, summary.csv, report.xlsx/md, ns3_validation.csv
```

## ขั้น 0 — ns-3 บนเครื่องนี้

```powershell
python split/stage0_ns3.py -c configs/examples/vienna_lte.yaml
python split/stage0_ns3.py -c configs/examples/vienna_lte.yaml --set network.file.select.max_sectors=12
```

ใช้ ns-3 ตาม config (ค่าตั้งต้น `channel.model: ns3_run`) ถ้า ns-3 ใช้ไม่ได้จะหยุด ไม่สลับไปสูตร analytic
(ยอมให้สลับได้ด้วย `--allow-fallback`) จากนั้นคัดลอกโฟลเดอร์งานไป HPC เช่น
`scp -r results/split/vienna_20261215-101500 hpc:~/cellsite_qopt/results/split/`

## ขั้น 1 — HPC

```bash
python split/stage1_hpc.py --from-stage0 results/split/vienna_20261215-101500 -c split/configs/hpc.yaml
python split/stage1_hpc.py --from-stage0 <job dir> -c split/configs/hpc.yaml --set problem.sinr_target_db=3 -o results/split/vienna_sinr3
python split/stage1_hpc.py --from-stage0 <job dir> -c split/configs/hpc.yaml --quantum off      # โจทย์ใหญ่เกินจำลองควอนตัม
sbatch --export=ALL,STAGE0=results/split/vienna_20261215-101500 split/hpc/stage1.slurm
sbatch --array=1-3 --export=ALL,LIST=jobs.txt split/hpc/stage1_array.slurm               # หลายงานพร้อมกัน (ดูหัวไฟล์)
```

- `--from-stage0`: ใช้ config ของขั้น 0 เป็นฐาน และใช้เสา + gain + noise จากขั้น 0 → **HPC ไม่ต้องมี ns-3**
  แก้ได้ทุกส่วน (`problem`, `classical`, `encoding`, `quantum`, ...) **ยกเว้น** `network`, `channel`, `experiment.seed`
  ซึ่งต้องรันขั้น 0 ใหม่ — ส่วนการตรวจด้วย ns-3 ย้ายไปทำในขั้น 3
- `split/configs/hpc.yaml` ขยายขีดจำกัดสำหรับโจทย์ใหญ่ (brute force 5×10⁷ แบบ, MILP 1 ชม., numpy ได้ถึง 30 คิวบิต)
- `--quantum sim` (ค่าตั้งต้น) train γ, β บน HPC เก็บใน `bundle.pkl` → ขั้น 2 ไม่ต้อง train ซ้ำ ; `--quantum off` ข้ามควอนตัม
- ถ้า HPC ติดตั้ง ns-3 เองได้ ไม่ต้องใช้ขั้น 0:
  `python split/stage1_hpc.py -c <โจทย์>.yaml -c split/configs/hpc_ns3.yaml -c split/configs/hpc.yaml`

### ขนาดโจทย์ (one_hot: คิวบิต = sector × ระดับกำลัง)

| sector × 3 ระดับ | คิวบิต | L^n | หมายเหตุ |
|---|---|---|---|
| 4 | 12 | 81 | เครื่องนี้พอ |
| 8 | 24 | 6,561 | train QAOA ≈ 256 MB/state — HPC สบาย |
| 10 | 30 | 59,049 | ≈ 16 GB/state — ต้อง node แรมมาก (`numpy.max_qubits: 30`) |
| > 10 | > 30 | — | จำลองควอนตัมไม่ไหว: `--quantum off` หรือ `encoding.name=binary` (2 คิวบิต/sector) ; MILP ยังเป็นคำตอบอ้างอิงได้ |

เครื่อง IBM มี 100+ คิวบิต แต่วงจรลึก (เกต 2 คิวบิต > `max_2q`) จะถูกกันไม่ให้ส่ง — ดู depth/2q จาก dry run ในขั้น 2 ก่อน

## ขั้น 2 — IBM Quantum

คัดลอก `<job dir>/stage1_hpc/bundle.pkl` มาที่เครื่องที่ตั้งค่าบัญชี IBM ไว้ (`python scripts/ibm_quantum.py save` / `check`)

```powershell
python split/stage2_ibm.py results/split/vienna_20261215-101500                  # dry run: เชื่อมต่อ + transpile + นับเกต ไม่เสียโควตา
python split/stage2_ibm.py <job dir> --submit                                    # ส่งงานจริง
python split/stage2_ibm.py <job dir> --set quantum.ansatz.reps=[1] --submit      # เฉพาะ p = 1
python split/stage2_ibm.py <job dir> --set quantum.backends.ibm.backend_name=ibm_torino --submit
python split/stage2_ibm.py <job dir> --backend aer --set quantum.backends.aer.noise=fake:FakeBrisbane   # ซ้อมด้วย noise model
```

- ค่าตั้งต้นอยู่ใน `split/configs/ibm.yaml` (sample บน `ibm`, `dry_run: true`, ไม่ fallback ไปเครื่องจำลองเงียบ ๆ)
- แก้ได้เฉพาะ `quantum.*` / `experiment.*` (ถ้า encoding/ansatz ไม่ตรงกับขั้น 1 จะ train ใหม่ที่นี่ ; `--retrain` บังคับ train ใหม่)
- job id จำไว้ใน `results/ibm_jobs.json`: คิวนานแล้วหลุด/หมดเวลา ให้รันคำสั่งเดิมซ้ำ จะดึงผล job เดิม ไม่ส่งใหม่

## ขั้น 3 — รวมผล + ตรวจด้วย ns-3

```powershell
python split/stage3_merge.py <job dir> --validate   # บนเครื่องที่มี ns-3 (เครื่องนี้) — ต้องมี stage1_hpc/ และ stage2_ibm/ ใน <job dir>
python split/stage3_merge.py <job dir>              # รวมผลอย่างเดียว (เครื่องไหนก็ได้)
```

ชื่อวิธีในรายงาน: `quantum_sim_p1` = เครื่องจำลอง (ขั้น 1), `quantum_p1` = ผลจากขั้น 2 (IBM)
`--validate` จำลอง LTE ทุกคำตอบ (classical + ควอนตัม) ที่ยังไม่เคยจำลอง

## ข้อควรระวัง

- ไฟล์ `.pkl` เป็น pickle ของ object ใน `qcellopt/` — ใช้ **โค้ด commit เดียวกัน** และ numpy รุ่นหลักเดียวกันทุกเครื่อง
  (เปิดเฉพาะไฟล์ที่สร้างเอง: pickle จากแหล่งที่ไม่น่าเชื่อถือรันโค้ดได้)
- ทดสอบ: `python -m pytest split/tests -q` (ไม่ต้องมี ns-3 / IBM)
