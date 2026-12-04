# คู่มือการตั้งค่า (จุดที่ปรับแต่งได้ทั้งหมด)

ค่าทั้งหมดอยู่ใน `configs/default.yaml` ไฟล์ config อื่นเขียนเฉพาะค่าที่ต่างจากค่าตั้งต้นก็พอ (โปรแกรมจะรวมกับค่าตั้งต้นให้)
แก้ค่าจาก command line ได้ด้วย `--set key.sub=value` เช่น `--set problem.sinr_target_db=8`
ค่าที่ใช้จริงในแต่ละครั้งจะถูกบันทึกไว้ที่ `results/<run>/config_resolved.yaml` เพื่อให้รันซ้ำได้

ป้าย: 🔬 = จุดที่น่าทดลองในงานวิจัย, ⚙️ = ตั้งให้ตรงกับระบบ/ข้อมูลจริง

---

## 1. `experiment`

| key | ค่าตั้งต้น | ความหมาย |
|---|---|---|
| `name` | default | ชื่อโฟลเดอร์ผลลัพธ์ |
| `seed` | 7 | seed ของการสุ่มทั้งหมด (เครือข่าย, จุดทดสอบ, shadowing, จุดเริ่ม optimizer) |
| `output_dir` | results | ที่เก็บผล |
| `save_plots` | true | บันทึก `network.png` |

## 2. `network` — เสาและ sector

### 2.1 เลือกแหล่งข้อมูล ⚙️
`network.source: random | file` — **เปลี่ยนจากสุ่มเป็นข้อมูลจริงได้ด้วยค่านี้ค่าเดียว** ขั้นอื่นไม่ต้องแก้

### 2.2 `network.random` (source = random)

| key | ค่าตั้งต้น | ความหมาย |
|---|---|---|
| `layout` | line | `hex` = รังผึ้ง (สถานีกลาง + วงแหวน), `line` = แนวเส้นตรง, `uniform` = สุ่มในพื้นที่สี่เหลี่ยม |
| `n_sites` | 2 | จำนวนสถานี |
| `sectors_per_site` | 2 | sector ต่อสถานี (ทั่วไปใช้ 3) |
| `isd_m` | 2500 | ระยะห่างระหว่างสถานี (hex/line) — ค่าตั้งต้นเลือกให้โจทย์ไม่ง่ายเกินไปภายใต้ UMa (ค่าเดิม 4000 m + TR 36.942 อยู่ใน `examples/prototype_tr36942.yaml`) |
| `area_m`, `min_site_dist_m` | 6000, 1500 | ขนาดพื้นที่และระยะห่างขั้นต่ำ (uniform) |
| `azimuth_offset_deg` | 60 | azimuth ของ sector แรก (0° = เหนือ, ตามเข็มนาฬิกา); sector ถัดไปห่างกัน 360/S |
| `azimuth_jitter_deg` | 0 | สุ่มเบี่ยง azimuth ±ค่านี้ → เครือข่ายไม่สมมาตร |
| `random_site_rotation` | false | หมุนชุด sector ของแต่ละสถานีแบบสุ่ม |
| `height_m`, `tilt_deg` | 25, 6 | ความสูงเสาและมุมก้ม |

### 2.3 `network.file` (source = file) ⚙️

| key | ความหมาย |
|---|---|
| `path` | path ของไฟล์ (สัมพัทธ์กับโฟลเดอร์โปรเจกต์) |
| `format` | `auto` (ดูจากนามสกุล) / `csv` / `xlsx` / `parquet` / `json` |
| `coords` | `xy` (เมตร) หรือ `latlon` (องศา จะแปลงเป็นเมตรรอบจุดอ้างอิงให้) |
| `columns` | map ชื่อมาตรฐาน → ชื่อคอลัมน์ในไฟล์: `site_id, sector_id, name, x, y, lat, lon, height, azimuth, tilt` |
| `filters` | กรองแถว `{คอลัมน์: ค่า หรือ [ค่า,...]}` เช่น ผู้ให้บริการ/ความถี่เดียวกัน |
| `select.center` | จุดกลาง `[x, y]` หรือ `[lat, lon]` (ไม่ใส่ = ค่าเฉลี่ย) |
| `select.radius_m` | เอาเฉพาะ sector ในรัศมี |
| `select.max_sites` | เอาเฉพาะ N สถานีที่ใกล้จุดกลางที่สุด |
| `select.max_sectors` | จำกัดจำนวน sector (**สำคัญ: คิวบิต = sector × คิวบิตต่อ sector**) |
| `select.dedupe_azimuth_deg` | ตัด cell ซ้ำที่อยู่สถานีเดียวกันและ azimuth ต่างกันไม่เกินค่านี้ (ข้อมูลจริงมีหลาย carrier) |
| `defaults` | ค่าที่ใช้เมื่อไม่มีคอลัมน์นั้น (`height_m`, `tilt_deg`, `azimuth_deg`) |

ไม่มีคอลัมน์ `site_id` → ถือว่าแถวที่พิกัดเดียวกันเป็นสถานีเดียวกัน
ตัวอย่าง: `configs/examples/from_file_xy.yaml`, `configs/examples/vienna_lte.yaml`

### 2.4 `network.test_points` — จุดที่ใช้ตรวจ SINR 🔬

| key | ค่าตั้งต้น | ความหมาย |
|---|---|---|
| `mode` | boresight | `boresight` = จุดบนแนวลำคลื่นหลักของแต่ละ sector, `random` = สุ่มในพื้นที่, `file` = อ่าน csv (`x_m, y_m[, serving_sector]`) |
| `per_sector` | 1 | จำนวนจุดต่อ sector (boresight) — มากขึ้น = เงื่อนไขมากขึ้น = QUBO หนาแน่นขึ้น |
| `distance_frac` / `distance_m` | 0.5 / null | ระยะจุดจากเสา (สัดส่วนของ ISD หรือเมตร) |
| `spread_deg` | 30 | กระจายมุมเมื่อ `per_sector > 1` |
| `n_random`, `margin_frac` | 20, 0.5 | (random) |
| `serving` | owner | `owner` = sector เจ้าของจุด, `strongest` = sector ที่ gain สูงสุด |
| `height_m` | 1.5 | ความสูงผู้ใช้ |

> จำนวนจุดทดสอบไม่เพิ่มคิวบิต (ในวิธี `unbalanced`) แต่เพิ่มพจน์ใน QUBO; ในวิธี `slack` จะเพิ่มคิวบิต `n_bits` ต่อจุด

## 3. `channel` — ช่องสัญญาณ

| key | ค่าตั้งต้น | ความหมาย |
|---|---|---|
| `model` ⚙️ | ns3_run | `ns3_run` = ns-3 คำนวณ gain (โปรแกรม `cellsite-ns3 --mode=gain`), `3gpp_analytic` = สูตรใน Python, `ns3_file` = อ่าน gain ที่ ns-3 คำนวณไว้ |
| `fallback` | 3gpp_analytic | โมเดลสำรองเมื่อ `model` ใช้ไม่ได้ (ไม่มี ns-3) — บันทึกเหตุผลใน `results.json → skipped.channel`; `null` = หยุดพร้อม error |
| `frequency_ghz` | 2.0 | ความถี่ (ส่งให้ ns-3 ด้วย) |
| `pathloss` 🔬 | tr38901_uma | (เฉพาะ `3gpp_analytic`) `tr36942_macro` (128.1 + 37.6 log10 R ที่ 2 GHz), `tr38901_uma`, `tr38901_umi`, `free_space` — `tr38901_uma` + `los: nlos` ให้ค่าเท่ากับ ns-3 UMa/NLOS (ตรวจใน `tests/`) |
| `los` | nlos | สำหรับ tr38901_* |
| `bs_above_rooftop_m` | 15 | สำหรับ tr36942_macro |
| `shadowing_db` 🔬 | 0 | σ ของ shadowing (สุ่มต่อคู่ จุด-สถานี) |
| `antenna.*` | 15 dBi, 65°, 20 dB | รูปแบบ 3GPP แนวนอน; `use_vertical: true` เพิ่มแนวตั้ง (`theta3db_deg`, `sla_v_db`, tilt) |
| `noise.bandwidth_hz`, `noise.noise_figure_db` | 10 MHz, 9 dB | N0 = -174 + 10log10(BW) + NF |
| `ns3.ns3_root` | auto | โฟลเดอร์ ns-3 (ที่มีไฟล์ `./ns3`); `auto` = หา `~/ns-3-dev`, `~/ns-3.*` ให้เอง |
| `ns3.launcher` | auto | `auto` (Windows → `wsl`, อื่น ๆ → `native`), `wsl`, `native` |
| `ns3.wsl_distro` | null | ชื่อ distro ของ WSL (null = ตัวตั้งต้น) |
| `ns3.program`, `ns3.auto_install` | cellsite-ns3, true | คัดลอก `ns3/cellsite-ns3/cellsite-ns3.cc` ไป `scratch/` และ build ให้เมื่อไฟล์เปลี่ยน |
| `ns3.scenario` 🔬 | UMa | `UMa`, `UMi` (street canyon), `RMa` — propagation model ของ ns-3 (TR 38.901) |
| `ns3.condition` 🔬 | nlos | `nlos`, `los`, `random` (สุ่ม LOS ตามความน่าจะเป็นของ 3GPP) |
| `ns3.shadowing` 🔬 | false | shadowing ของ ns-3 (sector ของ site เดียวกันได้ค่าเดียวกัน) |
| `ns3.gain_file` | null | (`ns3_file`) ไฟล์ `ue_id, sector_id, gain_db` |
| `ns3.timeout_s` | 600 | เวลาสูงสุดต่อการเรียก ns-3 |

## 4. `problem`

| key | ค่าตั้งต้น | ความหมาย |
|---|---|---|
| `objective` 🔬 | energy | `energy` = Σ(P0 + Δp·p) (ปิด = P_sleep), `tx_power` = Σp |
| `power_levels_dbm` 🔬 | [37, 40, 43] | ระดับกำลังส่ง L ระดับ (ใส่ `off` ได้) — **L มีผลต่อจำนวนคิวบิตโดยตรง** |
| `power_levels_w` | null | ใส่เป็นวัตต์แทน (ระดับห่างเท่ากันทำให้ `binary` encoding ตรงทุกค่า) |
| `sinr_target_db` 🔬 | 6 | Γ — ค่าที่ทำให้โจทย์ "ตึง" (มีคำตอบไม่มากนัก) น่าสนใจที่สุด ดูจำนวน `n_feasible` ใน results |
| `energy_model` | P0=130, Δp=4.7, P_sleep=75 | แบบจำลอง EARTH (Auer et al. 2011) |

## 5. `classical` — baseline

`methods`: ลิสต์วิธีที่จะรัน — `brute_force` (≤ `max_states` แบบ), `milp` (HiGHS, `time_limit_s`), `max_power`, `greedy`, `sa_qubo` (`sweeps`, `runs`, `T0`, `T1` — null = ตั้งอัตโนมัติ)

คำตอบอ้างอิง (`reference`) ใช้ `brute_force` ถ้ามี ไม่เช่นนั้นใช้ `milp` → ใช้คำนวณ P(optimal), gap

## 6. `encoding` — แปลงเป็น QUBO 🔬

| key | ค่าตั้งต้น | ตัวเลือก / ความหมาย |
|---|---|---|
| `name` | one_hot | ดูตารางด้านล่าง |
| `constraint_method` | unbalanced | `unbalanced`: −λ1·h + λ2·h² ไม่เพิ่มคิวบิต; `slack`: W(h − s)² เพิ่ม `n_bits` คิวบิตต่อเงื่อนไข; `none`: ไม่ใส่เงื่อนไข (ablation) |
| `objective_weight` | 1.0 | น้ำหนัก objective (normalize เป็นช่วง [0,1] แล้ว) |
| `validity_weight` | 2.0 | A: penalty รหัสที่ไม่ถูกต้อง |
| `unbalanced.lambda1/lambda2` | 20 / 50 | จูนกับค่าตั้งต้นปัจจุบัน (ต้นแบบเดิมใช้ 20 / 100) |
| `slack.weight/n_bits` | 50 / 3 | |
| `verify_max_qubits` | 22 | ไล่ทุก bitstring เพื่อตรวจว่า ground state ของ QUBO = คำตอบจริง |

| encoding | คิวบิต/sector (L=3) | ค่าระดับเป็นเชิงเส้นของบิต | penalty ความถูกต้อง | ใช้ XY mixer |
|---|---|---|---|---|
| `one_hot` | L (3) | ตรงทุกค่า | A(1−Σx)² | ✅ |
| `unary` (≈ domain wall) | L−1 (2) | ตรงทุกค่า | A·Σ x_{b+1}(1−x_b) | ❌ |
| `binary` | ⌈log2 L⌉ (2) | ตรงเมื่อระดับห่างเท่ากันในหน่วยวัตต์ ไม่เช่นนั้นประมาณ (`max_fit_error`) | ลงโทษรหัส ≥ L (ตรงเมื่อ ≤2 บิต) | ❌ |

**สิ่งที่ต้องดูทุกครั้ง**: `results.json → qubo.ground_state_matches_optimum` และ `optimum_rank_in_qubo`
ถ้าเป็น false แปลว่าน้ำหนัก penalty ไม่เหมาะ — ควอนตัมจะหาคำตอบที่ "ถูกต้องตาม QUBO" แต่ผิดตามโจทย์จริง ใช้ `configs/sweep_penalty.yaml` จูน
(ตัวอย่าง: `vienna_lte.yaml` กับ λ2 = 50 ของค่าตั้งต้นให้ false แต่ λ2 = 100 ให้ true — ไฟล์นี้จึงตั้ง λ2 = 100 ไว้ เป็นกรณีศึกษาว่าค่า penalty ต้องจูนต่อเครือข่าย)

## 7. `quantum` 🔬

### 7.1 `quantum.ansatz`

| key | ค่าตั้งต้น | ความหมาย |
|---|---|---|
| `name` | qaoa | `qaoa` หรือ `hea` |
| `reps` | [1, 2, 3] | จำนวนชั้น p ที่จะไล่ (ใช้ผลของ p ก่อนหน้าเป็นจุดเริ่ม) |
| `qaoa.mixer` | x | `x` (RX ทุกคิวบิต), `xy_ring` (XX+YY วงแหวนใน sector), `xy_full` (ทุกคู่ใน sector) — XY คงสถานะไว้ใน one-hot |
| `qaoa.init` | auto | `plus` = H ทุกคิวบิต, `w_state` = แต่ละ sector เป็น W state, `auto` = w_state เมื่อใช้ XY |
| `qaoa.cost_scale` | auto | หาร Hamiltonian ด้วย |สัมประสิทธิ์| สูงสุด เพื่อให้ช่วงของ γ คงที่ |
| `qaoa.gamma_init_max`, `beta_init_max` | π, π/2 | ช่วงสุ่มจุดเริ่ม (XY มักต้องการ γ ช่วงกว้างกว่า เช่น 3π) |
| `hea.form` | efficient_su2 | `efficient_su2` หรือ `real_amplitudes` |
| `hea.entanglement` | linear | `linear`, `circular`, `full`, `pairwise` |
| `hea.init`, `hea.init_scale` | plus, 0.1 | สถานะเริ่มและขนาดของมุมเริ่ม |

### 7.2 `quantum.train` — หาพารามิเตอร์

| key | ค่าตั้งต้น | ความหมาย |
|---|---|---|
| `backend` | numpy | `numpy` (เร็วสุด เฉพาะ qaoa ≤ ~22 คิวบิต), `statevector` (ทุก ansatz), `aer` (shot/noise), `ibm` (เครื่องจริง — มีค่าใช้จ่ายสูง) |
| `objective` | expectation | `expectation` = E[QUBO], `cvar` = เฉลี่ย α ส่วนที่ดีที่สุด (`cvar_alpha`) |
| `optimizer` | COBYLA | `COBYLA`, `Nelder-Mead`, `Powell`, `L-BFGS-B`, `SPSA` (ทนต่อ noise) |
| `maxiter`, `restarts` | 300, 5 | |
| `layerwise_warm_start` | true | p ใหม่เริ่มจาก (ก) INTERP ของ p ก่อนหน้า (ข) เติมชั้นศูนย์ |
| `shots` | 2048 | ต่อการประเมิน 1 ครั้ง (เมื่อ backend เป็นแบบ shot) |

### 7.3 `quantum.sample` — วัดผลด้วยพารามิเตอร์ที่ได้

| key | ค่าตั้งต้น | ความหมาย |
|---|---|---|
| `backend` | aer | แนวทางมาตรฐาน: train บนเครื่องจำลอง → sample บนเครื่องจริง (`ibm`) |
| `shots` | 4096 | |
| `fallback` | numpy | ใช้เมื่อ backend ข้างบนยังไม่พร้อม (null = ไม่ใช้ แต่ยัง train และนับเกตให้) |
| `emulate_shots` | true | backend แบบ exact จะสุ่ม shot ให้เทียบกับเครื่องจริงได้ ค่า exact อยู่ที่ `metrics.exact` |

### 7.4 `quantum.backends`
- `aer.noise`: `none` หรือ `fake:<ชื่อ>` เช่น `fake:FakeBrisbane`, `fake:FakeSherbrooke`, `fake:FakeTorino` (รายชื่อใน `qiskit_ibm_runtime.fake_provider`)
- `ibm.*`: ดู `docs/TODO_TO_RUN.md`

### 7.5 `quantum.resources`
- `target`: `basis` (rz, sx, x, cx), `fake:<ชื่อ>` (topology + เกตจริง), `ibm` (เครื่องที่เชื่อมต่อ), `none`
- `export_qasm`: บันทึก `circuit_<ansatz>_p<p>.qasm` (OpenQASM 3)

## 8. `validation` — ตรวจคำตอบด้วย ns-3 🔬

ข้ามอัตโนมัติถ้าไม่มี ns-3 (บันทึกใน `skipped.ns3_lte` / `skipped.ns3_gain_compare`)

| key | ค่าตั้งต้น | ความหมาย |
|---|---|---|
| `ns3_lte.enabled` | true | เอากำลังส่งของทุกวิธี (classical + quantum แต่ละ p) ไปจำลอง LTE downlink ใน ns-3 แล้ววัด SINR จริง |
| `ns3_lte.methods` | all | หรือลิสต์ชื่อวิธี เช่น `[brute_force, quantum_p1]` (คำตอบซ้ำกันรันครั้งเดียว) |
| `ns3_lte.channel` | auto | `ns3_model` = ใช้ propagation ของ ns-3 เอง (ตรวจข้ามโมเดล), `gain_matrix` = ใช้ gain ชุดที่ optimizer ใช้ (ตรวจผลระดับระบบล้วน ๆ), `auto` = `gain_matrix` เมื่อ `channel.model` เป็น ns-3 |
| `ns3_lte.sim_time_s`, `warmup_s` | 0.4, 0.1 | เวลาจำลองและช่วงที่ไม่นับ (ไม่มี fading จึงไม่ต้องนาน) |
| `ns3_lte.n_rb` | null | จำนวน RB (null = คำนวณจาก `channel.noise.bandwidth_hz`: 10 MHz → 50 RB) |
| `ns3_lte.tolerance_db` | 0 | ยอมให้ SINR ใน ns-3 ต่ำกว่าเป้าได้เท่านี้ |
| `ns3_gain_compare.enabled` | true | (เมื่อ `channel.model` ไม่ใช่ ns-3) ขอ gain จาก ns-3 มาเทียบ และตรวจว่าคำตอบอ้างอิงยังผ่าน SINR ภายใต้ gain ของ ns-3 |

ผลอยู่ที่ `results.json → validation`, `ns3_validation.csv` (ทุกวิธี × ทุกจุด) และคอลัมน์ `ns3_min_sinr_db`, `ns3_feasible` ใน `summary.csv`
- `phy_check_max_abs_db` ≈ 0 แปลว่า SINR ที่ PHY ของ ns-3 วัดได้ตรงกับสูตร SINR ของโจทย์ (เมื่อใช้ gain ของช่อง LTE เดียวกัน)
- `error_db_mean` = SINR จาก ns-3 − SINR ที่ทำนาย: ส่วนหนึ่งมาจาก noise (LTE คิด noise บน nRb×180 kHz = 9 MHz ส่วน Python ใช้ 10 MHz → ต่าง 0.46 dB, `settings.noise_bw_diff_db`) ที่เหลือมาจากความต่างของโมเดลช่องสัญญาณ

---

## ตัวชี้วัดในผลลัพธ์

| ตัวชี้วัด | ความหมาย |
|---|---|
| `p_valid` | ความน่าจะเป็นที่วัดได้รหัส encoding ที่ถูกต้อง |
| `p_feasible` | … และผ่าน SINR ทุกจุด |
| `p_optimal` | … และเป็นคำตอบที่ดีที่สุด (ตัวชี้วัดหลักของงาน QAOA) |
| `best_cost`, `gap_norm`, `approx_ratio` | คำตอบที่ดีที่สุดที่พบใน shot ทั้งหมด |
| `expected_qubo` | ค่าเฉลี่ย QUBO |
| `resources.transpiled.depth / n_2q` | ความลึกและจำนวนเกตสองคิวบิตหลัง transpile (ตัวบ่งชี้ว่ารันบนเครื่องจริงได้ดีแค่ไหน) |
| `timing_s` | เวลาแต่ละขั้น (เครือข่าย, channel, baseline, สร้าง QUBO, train, sample) |
| `sa_qubo.info.frac_optimal` | สัดส่วนรอบของ SA ที่ได้คำตอบดีที่สุด (เทียบกับ p_optimal) |

## แนวทางการทดลองที่แนะนำ

0. **ตรวจโมเดลช่องสัญญาณ**: รัน `examples/prototype_tr36942.yaml` แล้วดู `validation.ns3_gain_compare` — TR 36.942 ทำนาย path loss ต่ำกว่า UMa ของ ns-3 ราว 9 dB ทำให้คำตอบที่ "ผ่าน" ในโมเดลไม่ผ่านใน ns-3
1. **ตรวจ QUBO ก่อน**: `sweep_penalty.yaml` → เลือกชุดที่ `qubo_ground_ok = True` และ penalty ไม่ใหญ่เกินจำเป็น (penalty ใหญ่ทำให้ landscape ของ QAOA แบน)
2. **เทียบ encoding**: `sweep_encodings.yaml` — ดู p_optimal เทียบกับจำนวนคิวบิตและ n_2q (ตัวอย่างค่าตั้งต้น: one_hot 12 คิวบิต, unary/binary 8 คิวบิต)
3. **เทียบ mixer**: X vs XY บน one_hot (XY ไม่หลุดจาก one-hot แต่วงจรลึกกว่า)
4. **ผลของ noise**: `aer.noise: fake:...` เทียบกับไม่มี noise
5. **ขยายขนาด**: เพิ่ม `n_sites` / `sectors_per_site` / ระดับ — numpy จำลองได้ถึง ~22 คิวบิต; เกินนั้นใช้ `aer` (MPS: `aer.method: matrix_product_state`) หรือเครื่องจริง
6. **หลายเครือข่าย**: `sweep.seeds: [1,2,3,...]` แล้วเฉลี่ยผล
7. **ช่องสัญญาณสมจริงขึ้น**: `examples/ns3_full.yaml` (สุ่ม LOS + shadowing ของ ns-3) — ทุก seed ได้ realization ใหม่
