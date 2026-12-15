# split/ — รันแยกขั้น: HPC (ns-3 + classical) กับ IBM Quantum (เครื่องจริง)

โฟลเดอร์นี้ **ไม่แก้โค้ดเดิม** (`run.py`, `sweep.py`, `qcellopt/` ใช้ได้เหมือนเดิมทุกอย่าง) แค่เรียกฟังก์ชันชุดเดียวกัน
แล้วแบ่งงานออกเป็นขั้นที่สั่งรันแยกเครื่องได้ ส่งต่อกันด้วยไฟล์ `bundle.pkl` ไฟล์เดียว

```
 HPC (Linux + ns-3)                          เครื่องที่มีบัญชี IBM Quantum            HPC หรือเครื่องไหนก็ได้
┌──────────────────────────────┐  bundle.pkl  ┌────────────────────────────┐ stage2_ibm/ ┌──────────────────────────┐
│ stage1_hpc.py                │ ───────────► │ stage2_ibm.py              │ ──────────► │ stage3_merge.py          │
│ 1 network                    │              │ สร้าง QUBO ซ้ำจากโจทย์เดิม     │             │ รวมผล -> report เดียว      │
│ 2 channel gain + noise: ns-3 │              │ ใช้ γ,β จากขั้น 1             │             │ --validate (บน HPC):      │
│ 3 problem                    │              │ sample บน IBM (SamplerV2)   │             │   จำลอง LTE ใน ns-3 ด้วย   │
│ 4-6 classical + QUBO + SA    │              │ dry run ก่อน, --submit ส่งจริง│             │   คำตอบจากเครื่อง IBM      │
│ 7 train γ,β บนเครื่องจำลอง     │              │ job cache: รันซ้ำไม่ส่งซ้ำ     │             │                          │
│ 8 ตรวจคำตอบ classical ด้วย ns-3│              └────────────────────────────┘             └──────────────────────────┘
└──────────────────────────────┘
```

โฟลเดอร์ผลของงานหนึ่งชุด (job dir)

```
results/split/<name>_<เวลา>/
├─ stage1_hpc/   bundle.pkl, results.json, summary.csv, report.xlsx/md, gain_db.csv, ns3/, circuit_*.qasm
├─ stage2_ibm/   results.json (job id, ผลวัด), ibm_counts_p*.json, circuit_*.qasm, summary.csv
└─ final/        results.json, summary.csv, report.xlsx/md (+ ns3_validation.csv ถ้า --validate)
```

## ขั้น 1 — HPC: ns-3 + classical

```bash
python split/stage1_hpc.py -c configs/default.yaml -c split/configs/hpc.yaml
python split/stage1_hpc.py -c configs/examples/vienna_lte.yaml -c split/configs/hpc.yaml --set channel.ns3.ns3_root=$HOME/ns-3-dev
sbatch split/hpc/stage1.slurm                                         # ผ่าน SLURM (แก้ partition/module ในไฟล์ก่อน)
sbatch --export=ALL,CFG=configs/examples/vienna_lte.yaml split/hpc/stage1.slurm
sbatch --array=1-3 --export=ALL,LIST=jobs.txt split/hpc/stage1_array.slurm   # หลายโจทย์พร้อมกัน
```

- `-c` ใส่ได้หลายไฟล์ ซ้อนกันตามลำดับ: config ของโจทย์ แล้วตามด้วย `split/configs/hpc.yaml`
  (ns-3 แบบ `native`, ไม่ fallback ไปสูตร analytic, noise จาก ns-3, train บน numpy)
- `--quantum sim` (ค่าตั้งต้น) train γ, β บน HPC แล้วเก็บใน `bundle.pkl` → ขั้น 2 ไม่ต้อง train ซ้ำ
  `--quantum off` ข้ามควอนตัม (ขั้น 2 จะ train ให้เองบน numpy)
- `--no-validate` ไม่จำลอง LTE ใน ns-3 ตอนท้าย
- ไม่มีการเชื่อมต่อ IBM ในขั้นนี้เลย ถ้า config ตั้ง `quantum.sample.backend: ibm` ไว้จะเปลี่ยนเป็น `--sim-backend` (numpy) ให้

## ขั้น 2 — IBM Quantum

คัดลอก `<job dir>/stage1_hpc/bundle.pkl` (หรือทั้งโฟลเดอร์ `stage1_hpc`) มาที่เครื่องที่ตั้งค่าบัญชี IBM ไว้แล้ว
(`python scripts/ibm_quantum.py save` / `check`) เครื่องนี้ **ไม่ต้องมี ns-3**

```bash
python split/stage2_ibm.py results/split/default_123456                       # dry run: เชื่อมต่อ + transpile + นับเกต ไม่เสียโควตา
python split/stage2_ibm.py results/split/default_123456 --submit              # ส่งงานจริง
python split/stage2_ibm.py <job dir> --set quantum.ansatz.reps=[1] --submit   # เฉพาะ p = 1
python split/stage2_ibm.py <job dir> --set quantum.backends.ibm.backend_name=ibm_torino --submit
python split/stage2_ibm.py <job dir> --backend aer --set quantum.backends.aer.noise=fake:FakeBrisbane   # ซ้อมด้วย noise model
```

- ค่าตั้งต้นของขั้นนี้อยู่ใน `split/configs/ibm.yaml` (sample บน `ibm`, `dry_run: true`, ไม่ fallback ไปเครื่องจำลองเงียบ ๆ)
- แก้ได้เฉพาะ `quantum.*` / `experiment.*` — ถ้าต้องการเปลี่ยนโจทย์ (เสา, ช่องสัญญาณ, SINR, ระดับกำลัง, encoding ...) ต้องรันขั้น 1 ใหม่
  (ถ้าเปลี่ยน encoding/ansatz ใน `quantum` จนไม่ตรงกับขั้น 1 จะ train ใหม่ที่นี่ให้อัตโนมัติ; `--retrain` บังคับ train ใหม่)
- job id จำไว้ใน `results/ibm_jobs.json`: คิวนานแล้วหลุด/หมดเวลา (`result_timeout_s`) ให้รันคำสั่งเดิมซ้ำ จะดึงผล job เดิม ไม่ส่งใหม่

## ขั้น 3 — รวมผล (+ ตรวจด้วย ns-3)

```bash
python split/stage3_merge.py <job dir>              # รวมผลอย่างเดียว (เครื่องไหนก็ได้)
python split/stage3_merge.py <job dir> --validate   # บน HPC: คัดลอก stage2_ibm/ กลับไปไว้ใน <job dir> ก่อน
sbatch --export=ALL,JOB=<job dir> split/hpc/stage3_validate.slurm
```

ใน `final/summary.csv` และ `report.xlsx` ชื่อวิธี `quantum_sim_p1` = เครื่องจำลอง (ขั้น 1), `quantum_p1` = ผลจากขั้น 2 (IBM)
`--validate` จำลอง LTE เฉพาะคำตอบที่ยังไม่เคยจำลองในขั้น 1 (คำตอบเดิมใช้ผลจากขั้น 1)

## ข้อควรระวัง

- `bundle.pkl` เป็น pickle ของ object ใน `qcellopt/` — ใช้ **โค้ด branch/commit เดียวกัน** และ numpy รุ่นหลักเดียวกันทั้ง HPC และเครื่อง IBM
  (เปิดเฉพาะ bundle ที่สร้างเอง: pickle จากแหล่งที่ไม่น่าเชื่อถือรันโค้ดได้)
- `stage1_array.slurm` ใช้ `auto_install=false` — build ns-3 (`cellsite-ns3`) ให้เสร็จก่อนด้วย `stage1.slurm` หนึ่งครั้ง
- ทดสอบ: `python -m pytest split/tests -q` (ไม่ต้องมี ns-3 / IBM)
