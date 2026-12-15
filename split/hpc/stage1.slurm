#!/bin/bash
# ขั้น 1 บน HPC (SLURM): ns-3 + classical + train พารามิเตอร์ควอนตัมบนเครื่องจำลอง
#   sbatch split/hpc/stage1.slurm                                   # config ตั้งต้น
#   sbatch --export=ALL,CFG=configs/examples/vienna_lte.yaml split/hpc/stage1.slurm
#   sbatch --export=ALL,CFG=configs/examples/vienna_lte.yaml,EXTRA="--set problem.sinr_target_db=3" split/hpc/stage1.slurm
# แก้ partition / module / ที่อยู่ ns-3 ให้ตรงกับ HPC ที่ใช้
#SBATCH --job-name=cellsite-stage1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
##SBATCH --partition=compute

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
mkdir -p logs

# module load python/3.11            # ตามระบบของ HPC
# source .venv/bin/activate
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export PYTHONUNBUFFERED=1

CFG=${CFG:-configs/default.yaml}
NS3_ROOT=${NS3_ROOT:-auto}             # เช่น /home/$USER/ns-3-dev
OUT=${OUT:-results/split/$(basename "${CFG%.*}")_${SLURM_JOB_ID:-local}}

python split/stage1_hpc.py -c "$CFG" -c split/configs/hpc.yaml \
    --set channel.ns3.ns3_root="$NS3_ROOT" -o "$OUT" ${EXTRA:-}

echo "เสร็จขั้น 1 -> $OUT/stage1_hpc/bundle.pkl  (คัดลอกไปเครื่องที่ส่งงาน IBM แล้วรัน split/stage2_ibm.py $OUT)"
