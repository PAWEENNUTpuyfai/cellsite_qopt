#!/bin/bash
# ขั้น 1 หลายงานพร้อมกันด้วย SLURM array: หนึ่งบรรทัดใน LIST = อาร์กิวเมนต์ของ stage1_hpc.py หนึ่งงาน
#   (split/configs/hpc.yaml ใส่ให้อัตโนมัติ)
#   ตัวอย่าง LIST (แบบ A: ผลขั้น 0 หลายชุด / โจทย์เดียวกันหลายค่า):
#     --from-stage0 results/split/vienna_20261215-101500
#     --from-stage0 results/split/vienna_20261215-101500 --set problem.sinr_target_db=3 -o results/split/vienna_sinr3
#     --from-stage0 results/split/shanghai_20261215-102000 --quantum off
#   แบบ B (HPC มี ns-3; build ns-3 ให้เสร็จก่อนด้วย stage1.slurm หนึ่งครั้ง):
#     -c configs/examples/vienna_lte.yaml -c split/configs/hpc_ns3.yaml --set channel.ns3.auto_install=false
#   sbatch --array=1-3 --export=ALL,LIST=split/hpc/jobs.txt split/hpc/stage1_array.slurm
# หมายเหตุ: หลายบรรทัดที่ใช้ขั้น 0 ชุดเดียวกันต้องใส่ -o คนละโฟลเดอร์ ไม่งั้นเขียนทับ stage1_hpc/ เดียวกัน
#SBATCH --job-name=cellsite-stage1-arr
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%A_%a.out
##SBATCH --partition=compute

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
mkdir -p logs
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export PYTHONUNBUFFERED=1
: "${LIST:?ใส่ LIST=<ไฟล์รายการ> ผ่าน --export}"

LINE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$LIST")
EXTRA_OUT=""
if [[ "$LINE" != *"--from-stage0"* && "$LINE" != *" -o "* && "$LINE" != *"--out"* ]]; then
    EXTRA_OUT="-o results/split/arr_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
fi
# shellcheck disable=SC2086
eval python split/stage1_hpc.py $LINE -c split/configs/hpc.yaml $EXTRA_OUT
