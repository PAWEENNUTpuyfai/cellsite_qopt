# วิธีเพิ่มวิธีใหม่

ทุกจุดที่เลือกได้ใช้ `Registry` (`qcellopt/utils.py`): เขียนฟังก์ชัน/คลาสแล้วติด `@REGISTRY.register("ชื่อ")`
จากนั้นเรียกใช้ด้วยชื่อนั้นใน config ได้ทันที (โมดูลต้องถูก import — วางไว้ในไฟล์เดิมหรือ import ใน `__init__.py` ของแพ็กเกจนั้น)

| จะเพิ่ม | registry | ไฟล์ | สิ่งที่ต้องคืน |
|---|---|---|---|
| แหล่งข้อมูลเสา | `SITE_SOURCES` | `network/sites.py` | `(list[Sector], meta dict)` |
| วิธีวางจุดทดสอบ | `TEST_POINT_MODES` | `network/test_points.py` | `(points (U,2), owner (U,))` |
| โมเดลช่องสัญญาณ | `CHANNEL_MODELS` | `channel/` | gain เชิงเส้น `(U, n)` |
| path loss | `PATHLOSS_MODELS` | `channel/analytic.py` | dB ตามรูปของ `d2d` |
| objective | `OBJECTIVES` | `problem/__init__.py` | cost ต่อระดับ `(L,)` |
| baseline | `BASELINES` | `classical/__init__.py` | `Solution` (ระบุ `needs_qubo=True/False`) |
| encoding | `ENCODINGS` | `encoding/encodings.py` | คลาสสืบจาก `Encoding` |
| วิธีจัดการเงื่อนไข | `CONSTRAINT_METHODS` | `encoding/penalties.py` | เพิ่มพจน์ลง QUBO, คืนจำนวนคิวบิตที่เพิ่ม |
| ansatz | `ANSATZE` | `quantum/ansatz.py` | คลาสที่มี `n_params`, `initial_params`, `warm_start_from`, `circuit` (+ `numpy_probs` ถ้ามี) |
| backend | `BACKENDS` | `quantum/backends.py` | คลาสที่มี `exact` และ `distribution(ansatz, params, shots) -> (index, weight)` |

## ตัวอย่าง: encoding ใหม่

```python
@ENCODINGS.register("my_enc")
class MyEnc(Encoding):
    name = "my_enc"
    supports_xy = False

    @staticmethod
    def width(L): ...                         # คิวบิตต่อ sector
    def value_affine(self, i, values): ...    # ({qubit: coef}, const) ให้ได้ values[k] ที่สถานะ k
    def add_validity_penalty(self, qubo, i, weight): ...
    def encode_sector(self, k): ...           # -> bit array ยาว w
    def decode_sector_batch(self, Xs): ...    # (M, w) -> k หรือ -1
```
แล้วเพิ่มลงในเทสต์ `tests/test_core.py` (roundtrip + validity penalty)

## ตัวอย่าง: ansatz ใหม่ (เช่น multi-angle QAOA, warm-start QAOA, Grover mixer)

```python
@ANSATZE.register("ma_qaoa")
class MAQAOA:
    supports_numpy = False
    def __init__(self, qubo, enc, reps, cfg): ...
    n_params = ...
    def initial_params(self, rng): ...
    def warm_start_from(self, prev): return []
    def circuit(self, params, measure=True): ...   # QuantumCircuit, ตัวแปร x_v บนคิวบิต v
```
ใช้ด้วย `quantum.ansatz.name: ma_qaoa` และ `quantum.ansatz.ma_qaoa: {...}` (ส่งเข้ามาเป็น `cfg`)

## ตัวอย่าง: เพิ่มสิ่งที่ ns-3 จำลอง

โปรแกรม ns-3 อยู่ที่ `ns3/cellsite-ns3/cellsite-ns3.cc` (แก้แล้ว Python จะ build ใหม่ให้เองในการรันครั้งถัดไป)
- **ตัวเลือกใหม่ของ ns-3** (เช่น fading, scenario อื่น): เพิ่ม `cmd.AddValue(...)` ใน `main()` แล้วส่งค่าจาก Python
  โดยเพิ่ม key ใน `channel_args()` (`qcellopt/ns3/__init__.py`) หรือใน `args` ของ `run_lte()` (`qcellopt/ns3/validate.py`)
- **ตัวชี้วัดใหม่จาก LTE** (เช่น throughput): ต่อ trace เพิ่มใน `RunLte()` เขียนคอลัมน์ใหม่ลง `sinr.csv`
  แล้วอ่านใน `run_lte()` — ทุกคอลัมน์ที่ใส่ใน `methods[name]` จะไปอยู่ใน `results.json → validation.ns3_lte`
- **scenario แยก** (เช่น 5G-LENA): เขียนโปรแกรมใหม่ที่ส่งออก `gain.csv` (`ue_id, sector_id, gain_db`) แล้วใช้ `channel.model: ns3_file`
  หรือใช้คลาส `Ns3Runner` เรียกโปรแกรมนั้นโดยตั้ง `channel.ns3.program`

## แนวคิดที่ยังไม่ได้ทำ (เพิ่มได้ตามโครงข้างบน)
- QUBO → HUBO สำหรับ binary encoding ที่ระดับไม่เป็นเชิงเส้น (ต้องใช้เกตหลายคิวบิต)
- ansatz: multi-angle QAOA, warm-start QAOA (จาก SA/MILP relaxation), QAOA ที่ใช้ Grover mixer
- จำลอง XY QAOA เฉพาะ subspace one-hot (L^n มิติ) สำหรับโจทย์ใหญ่ — มีต้นแบบใน `../quantum_power_control_v2/qpc_core.py` (`qaoa_xy_subspace_state`)
- baseline: Foschini–Miljanic power control แบบต่อเนื่อง, genetic algorithm, D-Wave/neal
- objective อื่น: sum-rate, ผลรวมแบบถ่วงน้ำหนัก energy–coverage
