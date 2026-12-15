#!/bin/bash
# ขั้น 1 บน HPC (SLURM): classical + QUBO + train พารามิเตอร์ควอนตัมบนเครื่องจำลอง
#
# แบบ A (แนะนำ, HPC ไม่ต้องมี ns-3): รันขั้น 0 บนเครื่องที่มี ns-3 แล้วคัดลอกโฟลเดอร์งานมาไว้บน HPC
#   sbatch --export=ALL,STAGE0=results/split/vienna_20261215-101500 split/hpc/stage1.slurm
#   sbatch --export=ALL,STAGE0=results/split/vienna_20261215-101500,EXTRA="--set problem.sinr_target_db=3" split/hpc/stage1.slurm
# แบบ B (HPC ติดตั้ง ns-3 เอง):
#   sbatch --export=ALL,CFG=configs/examples/vienna_lte.yaml,NS3_ROOT=$HOME/ns-3-dev split/hpc/stage1.slurm
#
# แก้ partition / module / ทรัพยากรให้ตรงกับ HPC ที่ใช้ (train QAOA: แรม ≈ 16 B × 2^คิวบิต ต่อ process)
#SBATCH --job-name=cellsite-stage1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
##SBATCH --partition=compute

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
mkdir -p logs

# module load python/3.11            # ตามระบบของ HPC
# source .venv/bin/activate
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export PYTHONUNBUFFERED=1

if [ -n "${STAGE0:-}" ]; then
    python split/stage1_hpc.py --from-stage0 "$STAGE0" -c split/configs/hpc.yaml ${EXTRA:-}
    OUT=$STAGE0
else
    CFG=${CFG:-configs/default.yaml}
    NS3_ROOT=${NS3_ROOT:-auto}
    OUT=${OUT:-results/split/$(basename "${CFG%.*}")_${SLURM_JOB_ID:-local}}
    python split/stage1_hpc.py -c "$CFG" -c split/configs/hpc_ns3.yaml -c split/configs/hpc.yaml \
        --set channel.ns3.ns3_root="$NS3_ROOT" -o "$OUT" ${EXTRA:-}
fi

echo "เสร็จขั้น 1 -> $OUT/stage1_hpc/bundle.pkl  (คัดลอกไปเครื่องที่ส่งงาน IBM แล้วรัน split/stage2_ibm.py $OUT)"
